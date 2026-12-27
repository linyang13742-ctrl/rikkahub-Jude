package me.rerere.asr.providers

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import me.rerere.asr.ASRController
import me.rerere.asr.ASRProviderSetting
import me.rerere.asr.ASRState
import me.rerere.asr.ASRStatus
import me.rerere.asr.ASRUtterance
import me.rerere.asr.LocalVadAudioRecorder
import me.rerere.asr.appendAmplitude
import me.rerere.asr.calculateRmsAmplitude
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.UUID
import java.util.concurrent.TimeUnit

private const val TAG = "OpenAICompatibleASR"
private const val SAMPLE_RATE = 16_000

/**
 * 通用接口（OpenAI 兼容）语音识别：本地录音，停止后把 WAV 上传到
 * {baseUrl}/audio/transcriptions 并取回文字。
 *
 * 两种用法：
 * - 按键说话（onUtterance == null）：start 录音，stop 时上传一次。
 * - 全双工（onUtterance != null）：本地 VAD 断句，每说完一句话上传一次。
 */
class OpenAICompatibleASRController(
    private val context: Context,
    httpClient: OkHttpClient,
    private val provider: ASRProviderSetting.OpenAICompatible,
) : ASRController {
    private val _state = MutableStateFlow(ASRState(isAvailable = true))
    override val state: StateFlow<ASRState> = _state.asStateFlow()

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val client: OkHttpClient = httpClient.newBuilder()
        .callTimeout(60, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS)
        .writeTimeout(60, TimeUnit.SECONDS)
        .build()

    private var recordJob: Job? = null
    private var stopping = false
    private var onTranscriptChange: ((String) -> Unit)? = null
    private val pcm = ByteArrayOutputStream()
    private var vadRecorder: LocalVadAudioRecorder? = null
    private var utteranceId: String = ""

    @SuppressLint("MissingPermission")
    override fun start(onTranscriptChange: (String) -> Unit, onUtterance: ((ASRUtterance) -> Unit)?) {
        if (onUtterance != null) {
            startUtteranceMode(onUtterance)
            return
        }
        if (recordJob?.isActive == true) return
        this.onTranscriptChange = onTranscriptChange
        stopping = false
        synchronized(pcm) { pcm.reset() }
        _state.value = ASRState(status = ASRStatus.Connecting, isAvailable = true)
        recordJob = scope.launch { recordLoop() }
    }

    @SuppressLint("MissingPermission")
    private fun startUtteranceMode(onUtterance: (ASRUtterance) -> Unit) {
        if (vadRecorder != null) return
        _state.value = ASRState(status = ASRStatus.Connecting, isAvailable = true)
        val recorder = LocalVadAudioRecorder(
            context = context,
            outputDir = File(context.cacheDir, "asr_utterance"),
        )
        vadRecorder = recorder
        recorder.start(
            allowBargeIn = true,
            onSpeechStarted = {
                utteranceId = UUID.randomUUID().toString()
                onUtterance(ASRUtterance(id = utteranceId, text = "", isFinal = false, isSpeechStarted = true))
            },
            onAmplitude = { amplitude ->
                _state.update { it.copy(amplitudes = it.amplitudes.appendAmplitude(amplitude)) }
            },
            onUtterance = { file, _ ->
                scope.launch {
                    val text = transcribeWav(file.readBytes())
                    runCatching { file.delete() }
                    if (text != null) {
                        onUtterance(ASRUtterance(id = utteranceId.ifEmpty { UUID.randomUUID().toString() }, text = text, isFinal = true))
                    }
                }
            },
            onError = { message -> setError(message) },
        )
        _state.update { it.copy(status = ASRStatus.Listening, errorMessage = null) }
    }

    @SuppressLint("MissingPermission")
    private fun recordLoop() {
        val minBuffer = AudioRecord.getMinBufferSize(
            SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT,
        ).coerceAtLeast(3200)
        val recorder = runCatching {
            AudioRecord(
                MediaRecorder.AudioSource.VOICE_RECOGNITION,
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                minBuffer * 2,
            )
        }.getOrNull()
        if (recorder == null || recorder.state != AudioRecord.STATE_INITIALIZED) {
            runCatching { recorder?.release() }
            setError("无法初始化麦克风录音")
            return
        }
        try {
            recorder.startRecording()
            _state.update { it.copy(status = ASRStatus.Listening, errorMessage = null) }
            val buffer = ByteArray(1920)
            while (scope.isActive && !stopping) {
                val read = recorder.read(buffer, 0, buffer.size)
                if (read <= 0) continue
                synchronized(pcm) { pcm.write(buffer, 0, read) }
                val amplitude = calculateRmsAmplitude(buffer, read)
                _state.update { it.copy(amplitudes = it.amplitudes.appendAmplitude(amplitude)) }
            }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Throwable) {
            Log.e(TAG, "record failed", error)
            setError("录音失败：${error.message ?: error.javaClass.simpleName}")
        } finally {
            runCatching { recorder.stop() }
            runCatching { recorder.release() }
        }
    }

    override fun stop() {
        val vad = vadRecorder
        if (vad != null) {
            vadRecorder = null
            vad.stop()
            _state.update { it.copy(status = ASRStatus.Idle) }
            return
        }
        if (stopping) return
        val job = recordJob ?: return
        stopping = true
        _state.update { it.copy(status = ASRStatus.Stopping) }
        scope.launch {
            job.join()
            val data = synchronized(pcm) { pcm.toByteArray() }
            if (data.isEmpty()) {
                setError("没有录到声音")
                return@launch
            }
            val text = transcribeWav(wrapPcm16MonoAsWav(data, SAMPLE_RATE))
            if (text != null) {
                _state.update { it.copy(status = ASRStatus.Idle, transcript = text, errorMessage = null) }
                onTranscriptChange?.invoke(text)
            }
        }
    }

    private fun transcribeWav(wav: ByteArray): String? {
        val base = provider.baseUrl.trim().trimEnd('/')
        val url = if (base.endsWith("/audio/transcriptions")) base else "$base/audio/transcriptions"
        val bodyBuilder = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart("file", "audio.wav", wav.toRequestBody("audio/wav".toMediaType()))
            .addFormDataPart("model", provider.model.trim().ifBlank { "whisper-1" })
        if (provider.language.isNotBlank()) bodyBuilder.addFormDataPart("language", provider.language.trim())
        if (provider.prompt.isNotBlank()) bodyBuilder.addFormDataPart("prompt", provider.prompt.trim())
        val request = Request.Builder()
            .url(url)
            .addHeader("Authorization", "Bearer ${provider.apiKey.trim()}")
            .post(bodyBuilder.build())
            .build()
        return try {
            client.newCall(request).execute().use { response ->
                val raw = response.body?.string().orEmpty()
                if (!response.isSuccessful) {
                    setError("通用接口 ASR HTTP ${response.code}: ${raw.take(200)}")
                    return null
                }
                val text = runCatching { JSONObject(raw).optString("text") }.getOrNull().orEmpty().trim()
                if (text.isEmpty()) {
                    setError("通用接口 ASR 没有返回文字")
                    return null
                }
                text
            }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Throwable) {
            Log.e(TAG, "transcription failed", error)
            setError("通用接口 ASR 请求失败：${error.message ?: error.javaClass.simpleName}")
            null
        }
    }

    private fun setError(message: String) {
        _state.update { it.copy(status = ASRStatus.Error, errorMessage = message) }
    }

    override fun dispose() {
        stopping = true
        vadRecorder?.dispose()
        vadRecorder = null
        recordJob?.cancel()
        scope.cancel()
    }

    private fun wrapPcm16MonoAsWav(pcm: ByteArray, sampleRate: Int): ByteArray {
        val channels = 1
        val bitsPerSample = 16
        val byteRate = sampleRate * channels * bitsPerSample / 8
        val blockAlign = channels * bitsPerSample / 8
        val header = ByteArray(44)
        fun putAscii(offset: Int, value: String) {
            for (i in value.indices) header[offset + i] = value[i].code.toByte()
        }
        fun putIntLE(offset: Int, v: Int) {
            header[offset] = (v and 0xFF).toByte()
            header[offset + 1] = ((v shr 8) and 0xFF).toByte()
            header[offset + 2] = ((v shr 16) and 0xFF).toByte()
            header[offset + 3] = ((v shr 24) and 0xFF).toByte()
        }
        fun putShortLE(offset: Int, v: Int) {
            header[offset] = (v and 0xFF).toByte()
            header[offset + 1] = ((v shr 8) and 0xFF).toByte()
        }
        putAscii(0, "RIFF")
        putIntLE(4, pcm.size + 36)
        putAscii(8, "WAVE")
        putAscii(12, "fmt ")
        putIntLE(16, 16)
        putShortLE(20, 1)
        putShortLE(22, channels)
        putIntLE(24, sampleRate)
        putIntLE(28, byteRate)
        putShortLE(32, blockAlign)
        putShortLE(34, bitsPerSample)
        putAscii(36, "data")
        putIntLE(40, pcm.size)
        return header + pcm
    }
}
