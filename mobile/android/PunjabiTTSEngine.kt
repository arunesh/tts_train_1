/**
 * Punjabi TTS Engine for Android
 *
 * This class provides a complete TTS engine for Punjabi language using TensorFlow Lite models.
 * It handles text normalization, phoneme conversion, and audio synthesis.
 *
 * Usage:
 *   val tts = PunjabiTTSEngine(context)
 *   tts.initialize()
 *   val audio = tts.synthesize("ਸਤ ਸ਼੍ਰੀ ਅਕਾਲ")
 *   tts.playAudio(audio)
 *   tts.close()
 */

package com.example.punjabi_tts

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.min

class PunjabiTTSEngine(private val context: Context) {

    companion object {
        private const val TAG = "PunjabiTTS"

        // Audio configuration (must match training config)
        private const val SAMPLE_RATE = 22050
        private const val HOP_LENGTH = 256
        private const val N_MELS = 80

        // Model file names (place in assets folder)
        private const val ACOUSTIC_MODEL = "fastspeech2_punjabi.tflite"
        private const val VOCODER_MODEL = "mb_melgan_punjabi.tflite"
    }

    private var acousticInterpreter: Interpreter? = null
    private var vocoderInterpreter: Interpreter? = null
    private var textNormalizer: PunjabiTextNormalizer? = null
    private var phonemeConverter: PunjabiPhonemeConverter? = null

    /**
     * Initialize the TTS engine by loading models.
     */
    fun initialize() {
        // Configure TFLite options
        val options = Interpreter.Options().apply {
            numThreads = 4  // Use 4 CPU threads
            useNNAPI = false  // Disable NNAPI for better compatibility
        }

        // Load acoustic model
        val acousticBuffer = FileUtil.loadMappedFile(context, ACOUSTIC_MODEL)
        acousticInterpreter = Interpreter(acousticBuffer, options)

        // Load vocoder model
        val vocoderBuffer = FileUtil.loadMappedFile(context, VOCODER_MODEL)
        vocoderInterpreter = Interpreter(vocoderBuffer, options)

        // Initialize text processing
        textNormalizer = PunjabiTextNormalizer()
        phonemeConverter = PunjabiPhonemeConverter()
    }

    /**
     * Synthesize speech from Punjabi text.
     *
     * @param text Punjabi text (Gurmukhi script)
     * @return Audio samples as FloatArray
     */
    fun synthesize(text: String): FloatArray {
        require(acousticInterpreter != null) { "TTS engine not initialized" }
        require(vocoderInterpreter != null) { "TTS engine not initialized" }

        // Step 1: Normalize text
        val normalizedText = textNormalizer?.normalize(text) ?: text

        // Step 2: Convert to phonemes
        val phonemeIds = phonemeConverter?.textToPhonemeIds(normalizedText)
            ?: throw IllegalStateException("Phoneme converter not initialized")

        // Step 3: Generate mel-spectrogram
        val mel = generateMelSpectrogram(phonemeIds)

        // Step 4: Generate audio from mel-spectrogram
        val audio = melToAudio(mel)

        return audio
    }

    /**
     * Generate mel-spectrogram from phoneme IDs using acoustic model.
     */
    private fun generateMelSpectrogram(phonemeIds: IntArray): Array<FloatArray> {
        val interpreter = acousticInterpreter ?: throw IllegalStateException("Model not loaded")

        // Prepare input
        val inputShape = interpreter.getInputTensor(0).shape()
        val inputBuffer = ByteBuffer.allocateDirect(phonemeIds.size * 4).apply {
            order(ByteOrder.nativeOrder())
            phonemeIds.forEach { putInt(it) }
        }

        // Prepare output
        val outputShape = interpreter.getOutputTensor(0).shape()
        // Output shape: [batch, n_mels, mel_length]
        val melLength = outputShape[2]
        val outputBuffer = ByteBuffer.allocateDirect(N_MELS * melLength * 4).apply {
            order(ByteOrder.nativeOrder())
        }

        // Run inference
        interpreter.run(inputBuffer, outputBuffer)

        // Parse output
        outputBuffer.rewind()
        val floatBuffer = outputBuffer.asFloatBuffer()

        val mel = Array(N_MELS) { FloatArray(melLength) }
        for (i in 0 until N_MELS) {
            for (j in 0 until melLength) {
                mel[i][j] = floatBuffer.get()
            }
        }

        return mel
    }

    /**
     * Generate audio waveform from mel-spectrogram using vocoder.
     */
    private fun melToAudio(mel: Array<FloatArray>): FloatArray {
        val interpreter = vocoderInterpreter ?: throw IllegalStateException("Model not loaded")

        val nMels = mel.size
        val melLength = mel[0].size

        // Prepare input
        val inputBuffer = ByteBuffer.allocateDirect(nMels * melLength * 4).apply {
            order(ByteOrder.nativeOrder())
            for (i in 0 until nMels) {
                for (j in 0 until melLength) {
                    putFloat(mel[i][j])
                }
            }
        }

        // Prepare output
        val audioLength = melLength * HOP_LENGTH
        val outputBuffer = ByteBuffer.allocateDirect(audioLength * 4).apply {
            order(ByteOrder.nativeOrder())
        }

        // Run inference
        interpreter.run(inputBuffer, outputBuffer)

        // Parse output
        outputBuffer.rewind()
        val floatBuffer = outputBuffer.asFloatBuffer()

        val audio = FloatArray(audioLength)
        floatBuffer.get(audio)

        return audio
    }

    /**
     * Play synthesized audio.
     */
    fun playAudio(audioSamples: FloatArray) {
        // Convert float samples to 16-bit PCM
        val pcmData = ShortArray(audioSamples.size) {
            (audioSamples[it] * Short.MAX_VALUE).toInt().coerceIn(
                Short.MIN_VALUE.toInt(),
                Short.MAX_VALUE.toInt()
            ).toShort()
        }

        // Create AudioTrack
        val bufferSize = AudioTrack.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        )

        val audioTrack = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setSampleRate(SAMPLE_RATE)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build()
            )
            .setBufferSizeInBytes(bufferSize)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()

        // Play audio
        audioTrack.play()

        var offset = 0
        while (offset < pcmData.size) {
            val written = audioTrack.write(
                pcmData,
                offset,
                min(bufferSize / 2, pcmData.size - offset)
            )
            if (written > 0) {
                offset += written
            }
        }

        // Wait for playback to finish
        audioTrack.stop()
        audioTrack.release()
    }

    /**
     * Save audio to WAV file.
     */
    fun saveToWav(audioSamples: FloatArray, outputPath: String) {
        // Convert to 16-bit PCM
        val pcmData = ShortArray(audioSamples.size) {
            (audioSamples[it] * Short.MAX_VALUE).toInt().coerceIn(
                Short.MIN_VALUE.toInt(),
                Short.MAX_VALUE.toInt()
            ).toShort()
        }

        // Write WAV file
        java.io.FileOutputStream(outputPath).use { fos ->
            // WAV header
            val header = ByteBuffer.allocate(44).apply {
                order(ByteOrder.LITTLE_ENDIAN)
                // RIFF chunk
                put("RIFF".toByteArray())
                putInt(36 + pcmData.size * 2)
                put("WAVE".toByteArray())
                // fmt chunk
                put("fmt ".toByteArray())
                putInt(16)  // Subchunk size
                putShort(1)  // Audio format (PCM)
                putShort(1)  // Num channels
                putInt(SAMPLE_RATE)
                putInt(SAMPLE_RATE * 2)  // Byte rate
                putShort(2)  // Block align
                putShort(16)  // Bits per sample
                // data chunk
                put("data".toByteArray())
                putInt(pcmData.size * 2)
            }

            fos.write(header.array())

            // Write audio data
            val audioBuffer = ByteBuffer.allocate(pcmData.size * 2).apply {
                order(ByteOrder.LITTLE_ENDIAN)
                pcmData.forEach { putShort(it) }
            }
            fos.write(audioBuffer.array())
        }
    }

    /**
     * Clean up resources.
     */
    fun close() {
        acousticInterpreter?.close()
        vocoderInterpreter?.close()
        acousticInterpreter = null
        vocoderInterpreter = null
    }
}

/**
 * Punjabi text normalizer (simplified version)
 * For full implementation, see scripts/preprocessing/text_normalize.py
 */
class PunjabiTextNormalizer {
    fun normalize(text: String): String {
        var normalized = text

        // Unicode normalization
        normalized = java.text.Normalizer.normalize(normalized, java.text.Normalizer.Form.NFC)

        // Remove extra spaces
        normalized = normalized.trim().replace(Regex("\\s+"), " ")

        // TODO: Add number expansion, abbreviation expansion, etc.
        // For production, port the Python text_normalize.py logic

        return normalized
    }
}

/**
 * Punjabi phoneme converter
 * Maps Gurmukhi text to phoneme IDs
 */
class PunjabiPhonemeConverter {

    // Phoneme to ID mapping (must match training configuration)
    private val phonemeToId = mapOf(
        "PAD" to 0,
        "SIL" to 1,
        "SP" to 2,
        // Vowels
        "ə" to 3,
        "a" to 4,
        "aː" to 5,
        // ... add all phonemes from your config
    )

    fun textToPhonemeIds(text: String): IntArray {
        // TODO: Implement Gurmukhi to phoneme conversion
        // This requires a grapheme-to-phoneme (G2P) model or dictionary

        // For now, return dummy data
        // In production, you need to:
        // 1. Convert Gurmukhi characters to IPA/custom phonemes
        // 2. Map phonemes to IDs
        // 3. Add special tokens (SIL, PAD)

        return intArrayOf(1, 3, 4, 5, 1)  // Placeholder
    }
}
