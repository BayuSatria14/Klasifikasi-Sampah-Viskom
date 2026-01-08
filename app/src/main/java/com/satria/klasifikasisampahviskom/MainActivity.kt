package com.example.wasteclassifier

import android.app.Activity
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import android.view.View
import androidx.appcompat.app.AppCompatActivity
import com.example.wasteclassifier.databinding.ActivityMainBinding
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer
import java.nio.ByteBuffer
import java.nio.ByteOrder

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var tflite: Interpreter
    private val labels = arrayOf("Organik", "Anorganik", "Residu")
    private val imageSize = 224

    companion object {
        private const val REQUEST_CODE_CAMERA = 101
        private const val REQUEST_IMAGE_PICK = 1001
        private const val CONFIDENCE_THRESHOLD = 0.99f
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        tflite = Interpreter(FileUtil.loadMappedFile(this, "waste_model.tflite"))

        binding.btnOpenCamera.setOnClickListener {
            val intent = Intent(this, CameraActivity::class.java)
            startActivityForResult(intent, REQUEST_CODE_CAMERA)
        }
        binding.btnUpload.setOnClickListener { openGallery() }
    }

    private fun openGallery() {
        val intent = Intent(Intent.ACTION_PICK, MediaStore.Images.Media.EXTERNAL_CONTENT_URI)
        intent.type = "image/*"
        startActivityForResult(intent, REQUEST_IMAGE_PICK)
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (resultCode == RESULT_OK) {
            when (requestCode) {
                REQUEST_CODE_CAMERA -> {
                    val byteArray = data?.getByteArrayExtra("image_data")
                    if (byteArray != null) {
                        val bitmap = BitmapFactory.decodeByteArray(byteArray, 0, byteArray.size)
                        showResult(bitmap)
                    }
                }
                REQUEST_IMAGE_PICK -> {
                    val uri: Uri = data?.data ?: return
                    val bitmap = MediaStore.Images.Media.getBitmap(contentResolver, uri)
                    showResult(bitmap)
                }
            }
        }
    }

    private fun showResult(bitmap: Bitmap) {
        binding.layoutPlaceholder.visibility = View.GONE

        binding.imageResult.setImageBitmap(bitmap)
        binding.imageResult.visibility = View.VISIBLE
        binding.cardResult.visibility = View.VISIBLE

        val result = classifyImage(bitmap)
        val category = result.first
        val confidence = result.second

        if (confidence < CONFIDENCE_THRESHOLD) {
            binding.tvResult.text = "Objek Tidak Dikenali"
            binding.tvConfidence.text = "Pastikan objek adalah sampah dan terlihat jelas"
            binding.tvAdvice.visibility = View.GONE
        } else {
            binding.tvResult.text = "Klasifikasi: $category"
            binding.tvConfidence.text = "Confidence: ${String.format("%.2f%%", confidence * 100)}"

            // Menampilkan Saran
            binding.tvAdvice.visibility = View.VISIBLE
            binding.tvAdvice.text = getWasteAdvice(category)
        }
    }

    // Fungsi Tambahan untuk Saran Pengolahan
    private fun getWasteAdvice(category: String): String {
        return when (category) {
            "Organik" -> {
                "• Tempat Sampah HIJAU.\n" +
                        "• Cara Mengolah: Jadikan kompos (pupuk organik), pakan maggot, atau eco-enzyme untuk cairan pembersih alami."
            }
            "Anorganik" -> {
                "• Tempat Sampah KUNING.\n" +
                        "• Cara Mengolah: Bersihkan sisa makanan/minuman, pilah dan bawa ke Bank Sampah atau dibuat kerajinan tangan."
            }
            "Residu" -> {
                "• Tempat Sampah ABU-ABU.\n" +
                        "• Cara Mengolah: Karena sulit didaur ulang, bungkus rapat dan serahkan ke petugas sampah untuk dibawa ke TPA."
            }
            else -> ""
        }
    }

    /* ================= LOGIKA TENSORFLOW ================= */
    private fun classifyImage(bitmap: Bitmap): Pair<String, Float> {
        val resized = Bitmap.createScaledBitmap(bitmap, imageSize, imageSize, true)
        val buffer = convertBitmapToByteBuffer(resized)
        val output = TensorBuffer.createFixedSize(intArrayOf(1, 3), DataType.FLOAT32)
        tflite.run(buffer, output.buffer.rewind())
        val probs = output.floatArray

        val idx = probs.indices.maxByOrNull { probs[it] } ?: 0
        return labels[idx] to probs[idx]
    }

    private fun convertBitmapToByteBuffer(bitmap: Bitmap): ByteBuffer {
        val buffer = ByteBuffer.allocateDirect(4 * imageSize * imageSize * 3)
        buffer.order(ByteOrder.nativeOrder())
        val pixels = IntArray(imageSize * imageSize)
        bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
        var i = 0
        for (y in 0 until imageSize) {
            for (x in 0 until imageSize) {
                val v = pixels[i++]
                buffer.putFloat(((v shr 16 and 0xFF) - 127.5f) / 127.5f)
                buffer.putFloat(((v shr 8 and 0xFF) - 127.5f) / 127.5f)
                buffer.putFloat(((v and 0xFF) - 127.5f) / 127.5f)
            }
        }
        return buffer
    }

    override fun onDestroy() {
        super.onDestroy()
        tflite.close()
    }
}