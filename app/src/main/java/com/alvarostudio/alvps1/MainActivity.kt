package com.alvarostudio.alvps1

import android.app.Activity
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Typeface
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView

class MainActivity : Activity() {

    external fun stringFromJNI(): String
    external fun frameFromJNI(): IntArray
    external fun liveFrameFromJNI(): IntArray
    external fun liveInfoFromJNI(): String
    external fun loadExeFromJNI(data: ByteArray): String
    external fun setPadButtonsFromJNI(mask: Int): Int

    private lateinit var screen: ImageView
    private lateinit var statusText: TextView
    private lateinit var testText: TextView
    private lateinit var padText: TextView

    private var bitmap: Bitmap? = null
    private var bitmapAttached = false
    private var padMask = 0
    private var running = false
    private var frameCounter = 0
    private var statusCounter = 0
    private var fps = 0
    private var lastFpsTime = 0L

    private val handler = Handler(Looper.getMainLooper())

    private val frameRunnable = object : Runnable {
        override fun run() {
            val start = SystemClock.elapsedRealtime()
            drawFrame()
            if (running) {
                val used = SystemClock.elapsedRealtime() - start
                val delay = if (used >= 16) 0 else 16 - used
                handler.postDelayed(this, delay)
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val root = FrameLayout(this)
        root.setBackgroundColor(Color.BLACK)

        screen = ImageView(this)
        screen.setBackgroundColor(Color.rgb(16, 16, 32))
        screen.scaleType = ImageView.ScaleType.FIT_CENTER
        root.addView(
            screen,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT
            )
        )

        val info = LinearLayout(this)
        info.orientation = LinearLayout.VERTICAL
        info.gravity = Gravity.CENTER
        info.setBackgroundColor(Color.argb(150, 0, 0, 0))
        info.setPadding(dp(6), dp(2), dp(6), dp(2))

        val title = TextView(this)
        title.text = "AlvPS1 Motor Vivo"
        title.setTextColor(Color.WHITE)
        title.textSize = 16f
        title.gravity = Gravity.CENTER
        info.addView(title)

        statusText = makeLabel("Arrancando...")
        info.addView(statusText)

        testText = makeLabel("")
        testText.textSize = 11f
        info.addView(testText)

        padText = makeLabel("Pad: 0000")
        info.addView(padText)

        val infoParams = FrameLayout.LayoutParams(
            dp(470), ViewGroup.LayoutParams.WRAP_CONTENT
        )
        infoParams.gravity = Gravity.TOP or Gravity.CENTER_HORIZONTAL
        infoParams.topMargin = dp(4)
        root.addView(info, infoParams)

        val leftShoulders = LinearLayout(this)
        leftShoulders.orientation = LinearLayout.HORIZONTAL
        leftShoulders.addView(makeWideButton("L2", 0x0100, 56))
        leftShoulders.addView(makeWideButton("L1", 0x0400, 56))
        val leftShoulderParams = FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT,
            ViewGroup.LayoutParams.WRAP_CONTENT
        )
        leftShoulderParams.gravity = Gravity.TOP or Gravity.START
        leftShoulderParams.leftMargin = dp(8)
        leftShoulderParams.topMargin = dp(8)
        root.addView(leftShoulders, leftShoulderParams)

        val rightShoulders = LinearLayout(this)
        rightShoulders.orientation = LinearLayout.HORIZONTAL
        rightShoulders.addView(makeWideButton("R1", 0x0800, 56))
        rightShoulders.addView(makeWideButton("R2", 0x0200, 56))
        val rightShoulderParams = FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT,
            ViewGroup.LayoutParams.WRAP_CONTENT
        )
        rightShoulderParams.gravity = Gravity.TOP or Gravity.END
        rightShoulderParams.rightMargin = dp(8)
        rightShoulderParams.topMargin = dp(8)
        root.addView(rightShoulders, rightShoulderParams)

        val dpad = LinearLayout(this)
        dpad.orientation = LinearLayout.VERTICAL
        dpad.gravity = Gravity.CENTER
        dpad.addView(gridRow(spacer(), makeButton("↑", 0x0010), spacer()))
        dpad.addView(gridRow(makeButton("←", 0x0080), spacer(), makeButton("→", 0x0020)))
        dpad.addView(gridRow(spacer(), makeButton("↓", 0x0040), spacer()))
        val dpadParams = FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT,
            ViewGroup.LayoutParams.WRAP_CONTENT
        )
        dpadParams.gravity = Gravity.BOTTOM or Gravity.START
        dpadParams.leftMargin = dp(8)
        dpadParams.bottomMargin = dp(8)
        root.addView(dpad, dpadParams)

        val actions = LinearLayout(this)
        actions.orientation = LinearLayout.VERTICAL
        actions.gravity = Gravity.CENTER
        actions.addView(gridRow(spacer(), makeButton("△", 0x1000), spacer()))
        actions.addView(gridRow(makeButton("□", 0x8000), spacer(), makeButton("○", 0x2000)))
        actions.addView(gridRow(spacer(), makeButton("✕", 0x4000), spacer()))
        val actionParams = FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT,
            ViewGroup.LayoutParams.WRAP_CONTENT
        )
        actionParams.gravity = Gravity.BOTTOM or Gravity.END
        actionParams.rightMargin = dp(8)
        actionParams.bottomMargin = dp(8)
        root.addView(actions, actionParams)

        val startRow = LinearLayout(this)
        startRow.orientation = LinearLayout.HORIZONTAL
        startRow.gravity = Gravity.CENTER
        startRow.addView(makeWideButton("Select", 0x0001, 70))
        startRow.addView(makeWideButton("Start", 0x0008, 70))
        val startParams = FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT,
            ViewGroup.LayoutParams.WRAP_CONTENT
        )
        startParams.gravity = Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
        startParams.bottomMargin = dp(8)
        root.addView(startRow, startParams)

        setContentView(root)
        updatePad()

        val tests = stringFromJNI()
        testText.text = tests.lines()
            .filter {
                it.startsWith("Checks:") ||
                it.startsWith("Desconocidos:") ||
                it.startsWith("RESULTADO:")
            }
            .joinToString(" | ")
    }

    override fun onResume() {
        super.onResume()
        if (!running) {
            running = true
            lastFpsTime = SystemClock.elapsedRealtime()
            frameCounter = 0
            handler.post(frameRunnable)
        }
    }

    override fun onPause() {
        running = false
        handler.removeCallbacks(frameRunnable)
        padMask = 0
        updatePad()
        super.onPause()
    }

    private fun drawFrame() {
        val frame = liveFrameFromJNI()
        if (frame.size < 2) return

        val width = frame[0]
        val height = frame[1]
        if (width <= 0 || height <= 0) return
        if (frame.size < 2 + width * height) return

        var current = bitmap
        if (current == null || current.width != width || current.height != height) {
            current = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            bitmap = current
            bitmapAttached = false
        }
        current.setPixels(frame, 2, width, 0, 0, width, height)
        if (!bitmapAttached) {
            screen.setImageBitmap(current)
            bitmapAttached = true
        } else {
            screen.invalidate()
        }

        frameCounter++
        val now = SystemClock.elapsedRealtime()
        val elapsed = now - lastFpsTime
        if (elapsed >= 1000) {
            fps = (frameCounter * 1000 / elapsed).toInt()
            frameCounter = 0
            lastFpsTime = now
        }

        statusCounter++
        if (statusCounter >= 10) {
            statusCounter = 0
            statusText.text = liveInfoFromJNI() + " | FPS: " + fps
        }
    }

    private fun updatePad() {
        val confirmed = setPadButtonsFromJNI(padMask)
        padText.text = String.format("Pad: %04X", confirmed)
    }

    private fun makeLabel(text: String): TextView {
        val label = TextView(this)
        label.text = text
        label.setTextColor(Color.rgb(0, 255, 128))
        label.textSize = 12f
        label.typeface = Typeface.MONOSPACE
        label.gravity = Gravity.CENTER
        return label
    }

    private fun makeButton(label: String, bit: Int): Button {
        val button = Button(this)
        button.text = label
        button.textSize = 16f
        button.isAllCaps = false
        button.setTextColor(Color.WHITE)
        button.setBackgroundColor(Color.rgb(45, 45, 45))
        button.alpha = 0.72f
        button.setMinWidth(0)
        button.setMinHeight(0)
        button.minimumWidth = 0
        button.minimumHeight = 0
        button.setPadding(0, 0, 0, 0)
        val params = LinearLayout.LayoutParams(dp(46), dp(42))
        params.setMargins(dp(2), dp(2), dp(2), dp(2))
        button.layoutParams = params
        button.setOnTouchListener { view, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    padMask = padMask or bit
                    view.alpha = 0.5f
                    updatePad()
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    padMask = padMask and bit.inv()
                    view.alpha = 0.72f
                    updatePad()
                }
            }
            true
        }
        return button
    }

    private fun makeWideButton(label: String, bit: Int, widthDp: Int): Button {
        val button = makeButton(label, bit)
        button.textSize = 13f
        val params = LinearLayout.LayoutParams(dp(widthDp), dp(34))
        params.setMargins(dp(3), dp(3), dp(3), dp(3))
        button.layoutParams = params
        return button
    }

    private fun spacer(): View {
        val view = View(this)
        val params = LinearLayout.LayoutParams(dp(46), dp(42))
        params.setMargins(dp(2), dp(2), dp(2), dp(2))
        view.layoutParams = params
        return view
    }

    private fun gridRow(vararg views: View): LinearLayout {
        val row = LinearLayout(this)
        row.orientation = LinearLayout.HORIZONTAL
        row.gravity = Gravity.CENTER
        for (view in views) {
            row.addView(view)
        }
        return row
    }

    private fun dp(value: Int): Int {
        return (value * resources.displayMetrics.density).toInt()
    }

    companion object {
        init {
            System.loadLibrary("native-lib")
        }
    }
}