;; lib/audio.scm — Comprehensive Audio & Speech DSP Library for LiTorch
;;
;; Load via: (import "audio")
;;
;; Combines vectorized PyTorch tensor operations (STFT/ISTFT, Mel/MFCC, Time-Domain
;; Constant-Q Transform via `nn-conv1d`, Cepstrum, YIN pitch tracking, Phase Vocoder,
;; FIR filtering, autocorrelation) with compiled native C++17 kernels (`define-native-module`)
;; for sequential recurrences (IIR/biquad `lfilter`, Levinson-Durbin LPC, TD-PSOLA,
;; COLA overlap-add, Schroeder reverb, and dependency-free binary WAV I/O).

(define %audio-pi 3.141592653589793)
(define %audio-2pi 6.283185307179586)

;; ==================== 1. Native C++17 Sequential DSP Kernels ====================

(define-native-module
  (c-macos-ldflags "-framework" "AudioToolbox" "-framework" "CoreAudio" "-framework" "CoreFoundation")
  (c-preamble "
#ifdef __APPLE__
#include <AudioToolbox/AudioToolbox.h>
#include <CoreAudio/CoreAudio.h>
#include <CoreFoundation/CoreFoundation.h>
#include <atomic>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

namespace {
static std::string lt_cfstring_to_utf8(CFStringRef s) {
  if (!s) return \"\";
  CFIndex max_sz = CFStringGetMaximumSizeForEncoding(CFStringGetLength(s), kCFStringEncodingUTF8) + 1;
  std::vector<char> buf(static_cast<size_t>(max_sz), 0);
  if (CFStringGetCString(s, buf.data(), max_sz, kCFStringEncodingUTF8)) {
    return std::string(buf.data());
  }
  return \"\";
}

struct LtMacAudioCap {
  AudioQueueRef queue = nullptr;
  int64_t sr = 16000;
  int64_t channels = 1;
  std::atomic<bool> running{false};
  std::mutex mu;
  std::vector<float> pending;
};

static void lt_aq_input_cb(void* user_data,
                           AudioQueueRef aq,
                           AudioQueueBufferRef buf,
                           const AudioTimeStamp*,
                           UInt32 num_packets,
                           const AudioStreamPacketDescription*) {
  auto* sess = static_cast<LtMacAudioCap*>(user_data);
  if (sess && num_packets > 0 && buf && buf->mAudioDataByteSize >= sizeof(float)) {
    const float* p = static_cast<const float*>(buf->mAudioData);
    size_t n = buf->mAudioDataByteSize / sizeof(float);
    std::lock_guard<std::mutex> lk(sess->mu);
    sess->pending.insert(sess->pending.end(), p, p + n);
  }
  if (sess && sess->running.load(std::memory_order_relaxed)) {
    AudioQueueEnqueueBuffer(aq, buf, 0, nullptr);
  }
}

static torch::Tensor lt_interleaved_to_tensor(const std::vector<float>& samples, int64_t ch) {
  int64_t frames = static_cast<int64_t>(samples.size()) / std::max<int64_t>(1, ch);
  if (frames <= 0) return torch::empty({0}, torch::kFloat32);
  if (ch == 1) {
    auto t = torch::empty({frames}, torch::kFloat32);
    std::memcpy(t.data_ptr<float>(), samples.data(), static_cast<size_t>(frames) * sizeof(float));
    return t;
  }
  auto t = torch::empty({ch, frames}, torch::kFloat32);
  float* op = t.data_ptr<float>();
  for (int64_t i = 0; i < frames; ++i) {
    for (int64_t c = 0; c < ch; ++c) {
      op[c * frames + i] = samples[static_cast<size_t>(i * ch + c)];
    }
  }
  return t;
}

static std::mutex g_mac_cap_mu;
static int64_t g_mac_cap_next_id = 1;
static std::map<int64_t, std::shared_ptr<LtMacAudioCap>> g_mac_caps;
} // namespace
#endif
")

  ;; Direct Form II Transposed IIR difference equation:
  ;;   a[0]*y[n] = sum_k b[k]*x[n-k] - sum_{k>=1} a[k]*y[n-k]
  ((%audio-lfilter-native (b tensor) (a tensor) (x tensor) -> tensor)
   (c-inline "[&]() -> torch::Tensor {
      auto bc = v_b.detach().to(torch::kCPU, torch::kFloat64).contiguous();
      auto ac = v_a.detach().to(torch::kCPU, torch::kFloat64).contiguous();
      auto xc = v_x.detach().to(torch::kCPU, torch::kFloat64).contiguous();
      int64_t nb = bc.numel(), na = ac.numel(), n = xc.numel();
      if (na < 1 || nb < 1) throw litorch::LispError(\"audio-lfilter: empty filter coefficients\");
      const double* bp_raw = bc.data_ptr<double>();
      const double* ap_raw = ac.data_ptr<double>();
      double a0 = ap_raw[0];
      if (std::abs(a0) < 1e-18) throw litorch::LispError(\"audio-lfilter: a[0] must be non-zero\");
      int64_t ord = std::max(nb, na);
      std::vector<double> bv(ord, 0.0), av(ord, 0.0);
      for (int64_t i = 0; i < nb; ++i) bv[i] = bp_raw[i] / a0;
      for (int64_t i = 0; i < na; ++i) av[i] = ap_raw[i] / a0;
      int64_t m = ord - 1;
      std::vector<double> z(m, 0.0);
      auto out = torch::empty({n}, torch::kFloat32);
      const double* xp = xc.data_ptr<double>();
      float* yp = out.data_ptr<float>();
      for (int64_t i = 0; i < n; ++i) {
        double xi = xp[i];
        double yi = bv[0] * xi + (m > 0 ? z[0] : 0.0);
        for (int64_t j = 0; j < m - 1; ++j) {
          z[j] = bv[j + 1] * xi - av[j + 1] * yi + z[j + 1];
        }
        if (m > 0) z[m - 1] = bv[m] * xi - av[m] * yi;
        yp[i] = static_cast<float>(yi);
      }
      return out.to(v_x.device());
   }()"))

  ;; Overlap-add synthesis of frames [T, N] with window [N] and hop size H
  ((%audio-overlap-add-native (frames tensor) (win tensor) (hop int64) (out-len int64) -> tensor)
   (c-inline "[&]() -> torch::Tensor {
      auto fc = v_frames.detach().to(torch::kCPU, torch::kFloat32).contiguous();
      auto wc = v_win.detach().to(torch::kCPU, torch::kFloat32).contiguous();
      int64_t nf = fc.size(0);
      int64_t wl = fc.size(1);
      int64_t total = v_out_len > 0 ? v_out_len : ((nf - 1) * v_hop + wl);
      auto y = torch::zeros({total}, torch::kFloat32);
      auto wsum = torch::zeros({total}, torch::kFloat32);
      const float* fp = fc.data_ptr<float>();
      const float* wp = wc.data_ptr<float>();
      float* yp = y.data_ptr<float>();
      float* sp = wsum.data_ptr<float>();
      for (int64_t f = 0; f < nf; ++f) {
        int64_t base = f * v_hop;
        const float* row = fp + f * wl;
        for (int64_t j = 0; j < wl; ++j) {
          int64_t idx = base + j;
          if (idx >= 0 && idx < total) {
            float w = wp[j];
            yp[idx] += row[j] * w;
            sp[idx] += w * w;
          }
        }
      }
      for (int64_t i = 0; i < total; ++i) {
        if (sp[i] > 1e-8f) yp[i] /= sp[i];
      }
      return y.to(v_frames.device());
   }()"))

  ;; Levinson-Durbin recursion solving Toeplitz Yule-Walker equations from autocorrelation r[0..p]
  ;; Returns packed float64 tensor of length (2*p + 2):
  ;;   [a_0(=1), a_1, ..., a_p,  gain,  k_1, ..., k_p]
  ((%audio-levinson-native (r tensor) (order int64) -> tensor)
   (c-inline "[&]() -> torch::Tensor {
      auto rc = v_r.detach().to(torch::kCPU, torch::kFloat64).contiguous();
      int64_t p = v_order;
      if (rc.numel() < p + 1) throw litorch::LispError(\"audio-lpc: autocorrelation shorter than order+1\");
      const double* r = rc.data_ptr<double>();
      std::vector<double> a(p + 1, 0.0), a_prev(p + 1, 0.0), k_ref(p, 0.0);
      a[0] = 1.0;
      double err = r[0];
      if (err <= 1e-18) {
        auto pack = torch::zeros({2 * p + 2}, torch::kFloat64);
        pack[0] = 1.0;
        return pack;
      }
      for (int64_t m = 1; m <= p; ++m) {
        double acc = r[m];
        for (int64_t j = 1; j < m; ++j) acc += a[j] * r[m - j];
        double km = -acc / err;
        // Clamp reflection coefficient strictly inside (-1, 1) for filter stability
        if (km >  0.9999) km =  0.9999;
        if (km < -0.9999) km = -0.9999;
        k_ref[m - 1] = km;
        a_prev = a;
        for (int64_t j = 1; j < m; ++j) a[j] = a_prev[j] + km * a_prev[m - j];
        a[m] = km;
        err *= (1.0 - km * km);
        if (err < 1e-18) err = 1e-18;
      }
      auto pack = torch::zeros({2 * p + 2}, torch::kFloat64);
      double* pp = pack.data_ptr<double>();
      for (int64_t i = 0; i <= p; ++i) pp[i] = a[i];
      pp[p + 1] = std::sqrt(err);
      for (int64_t i = 0; i < p; ++i) pp[p + 2 + i] = k_ref[i];
      return pack;
   }()"))

  ;; Time-Domain Pitch-Synchronous Overlap-Add (TD-PSOLA)
  ;; pitch_ratio > 1 raises pitch; time_ratio > 1 lengthens duration.
  ((%audio-psola-native (x tensor) (marks tensor) (pitch-ratio float64) (time-ratio float64) -> tensor)
   (c-inline "[&]() -> torch::Tensor {
      auto xc = v_x.detach().to(torch::kCPU, torch::kFloat32).contiguous();
      auto mc = v_marks.detach().to(torch::kCPU, torch::kFloat64).contiguous();
      int64_t n = xc.numel();
      int64_t nm = mc.numel();
      if (nm < 3) return xc.clone();
      int64_t out_n = std::max<int64_t>(1, static_cast<int64_t>(std::llround(n * v_time_ratio)));
      auto y = torch::zeros({out_n}, torch::kFloat32);
      auto wsum = torch::zeros({out_n}, torch::kFloat32);
      const float* xp = xc.data_ptr<float>();
      const double* mp = mc.data_ptr<double>();
      float* yp = y.data_ptr<float>();
      float* sp = wsum.data_ptr<float>();

      const double pi = 3.14159265358979323846;
      double t_syn = mp[0] * v_time_ratio;
      int64_t k = 1;
      while (t_syn < static_cast<double>(out_n)) {
        double t_ana = t_syn / v_time_ratio;
        while (k + 1 < nm - 1 && std::abs(mp[k + 1] - t_ana) <= std::abs(mp[k] - t_ana)) {
          ++k;
        }
        double ta_left  = mp[k] - mp[k - 1];
        double ta_right = mp[k + 1] - mp[k];
        double T_local  = 0.5 * (ta_left + ta_right);
        if (T_local < 4.0) T_local = 4.0;
        int64_t half_w = std::max<int64_t>(2, static_cast<int64_t>(std::llround(T_local)));
        int64_t c_ana = static_cast<int64_t>(std::llround(mp[k]));
        int64_t c_syn = static_cast<int64_t>(std::llround(t_syn));

        for (int64_t d = -half_w; d <= half_w; ++d) {
          int64_t ai = c_ana + d;
          int64_t si = c_syn + d;
          if (ai >= 0 && ai < n && si >= 0 && si < out_n) {
            float w = static_cast<float>(0.5 * (1.0 + std::cos(pi * static_cast<double>(d) / static_cast<double>(half_w))));
            yp[si] += xp[ai] * w;
            sp[si] += w;
          }
        }
        double T_syn = T_local / v_pitch_ratio;
        if (T_syn < 2.0) T_syn = 2.0;
        t_syn += T_syn;
      }
      for (int64_t i = 0; i < out_n; ++i) {
        if (sp[i] > 1e-6f) yp[i] /= sp[i];
      }
      return y.to(v_x.device());
   }()"))

  ;; Schroeder comb filter: y[n] = x[n] + feedback * y[n - D] (with optional LP damping)
  ((%audio-comb-native (x tensor) (delay int64) (feedback float64) (damp float64) -> tensor)
   (c-inline "[&]() -> torch::Tensor {
      auto xc = v_x.detach().to(torch::kCPU, torch::kFloat32).contiguous();
      int64_t n = xc.numel();
      int64_t D = std::max<int64_t>(1, v_delay);
      std::vector<float> buf(D, 0.0f);
      auto out = torch::empty({n}, torch::kFloat32);
      const float* xp = xc.data_ptr<float>();
      float* yp = out.data_ptr<float>();
      int64_t idx = 0;
      float store = 0.0f;
      float d1 = static_cast<float>(v_damp);
      float d2 = 1.0f - d1;
      float fb = static_cast<float>(v_feedback);
      for (int64_t i = 0; i < n; ++i) {
        float y = buf[idx];
        store = y * d2 + store * d1;
        buf[idx] = xp[i] + store * fb;
        yp[i] = y;
        if (++idx >= D) idx = 0;
      }
      return out.to(v_x.device());
   }()"))

  ;; Schroeder allpass diffuser: y[n] = -g*x[n] + buf[idx]; buf[idx] = x[n] + g*y[n]
  ((%audio-allpass-native (x tensor) (delay int64) (gain float64) -> tensor)
   (c-inline "[&]() -> torch::Tensor {
      auto xc = v_x.detach().to(torch::kCPU, torch::kFloat32).contiguous();
      int64_t n = xc.numel();
      int64_t D = std::max<int64_t>(1, v_delay);
      std::vector<float> buf(D, 0.0f);
      auto out = torch::empty({n}, torch::kFloat32);
      const float* xp = xc.data_ptr<float>();
      float* yp = out.data_ptr<float>();
      int64_t idx = 0;
      float g = static_cast<float>(v_gain);
      for (int64_t i = 0; i < n; ++i) {
        float b = buf[idx];
        float xi = xp[i];
        float yi = b - g * xi;
        buf[idx] = xi + g * b;
        yp[i] = yi;
        if (++idx >= D) idx = 0;
      }
      return out.to(v_x.device());
   }()"))

  ;; Dependency-free binary WAV writer (16-bit PCM, mono [N] or multi-channel [C, N])
  ((%audio-wav-write-native (x tensor) (sr int64) (path string) -> bool)
   (c-inline "[&]() -> bool {
      auto xc = v_x.detach().to(torch::kCPU, torch::kFloat32).contiguous();
      int64_t ch = 1, frames = 0;
      if (xc.dim() == 1) {
        frames = xc.size(0);
      } else if (xc.dim() == 2) {
        ch = xc.size(0);
        frames = xc.size(1);
      } else {
        throw litorch::LispError(\"audio-save!: expected 1D [N] or 2D [C, N] tensor\");
      }
      std::FILE* f = std::fopen(v_path.c_str(), \"wb\");
      if (!f) throw litorch::LispError(\"audio-save!: cannot open '\" + v_path + \"' for writing\");
      auto w16 = [&](uint16_t v) { uint8_t b[2] = {uint8_t(v & 0xFF), uint8_t((v >> 8) & 0xFF)}; std::fwrite(b, 1, 2, f); };
      auto w32 = [&](uint32_t v) { uint8_t b[4] = {uint8_t(v & 0xFF), uint8_t((v >> 8) & 0xFF), uint8_t((v >> 16) & 0xFF), uint8_t((v >> 24) & 0xFF)}; std::fwrite(b, 1, 4, f); };
      uint32_t data_bytes = static_cast<uint32_t>(frames * ch * 2);
      std::fwrite(\"RIFF\", 1, 4, f);
      w32(36 + data_bytes);
      std::fwrite(\"WAVE\", 1, 4, f);
      std::fwrite(\"fmt \", 1, 4, f);
      w32(16);
      w16(1);  // PCM
      w16(static_cast<uint16_t>(ch));
      w32(static_cast<uint32_t>(v_sr));
      w32(static_cast<uint32_t>(v_sr * ch * 2));
      w16(static_cast<uint16_t>(ch * 2));
      w16(16);
      std::fwrite(\"data\", 1, 4, f);
      w32(data_bytes);
      const float* xp = xc.data_ptr<float>();
      std::vector<int16_t> pcm(static_cast<size_t>(frames * ch));
      for (int64_t i = 0; i < frames; ++i) {
        for (int64_t c = 0; c < ch; ++c) {
          float s = (xc.dim() == 1) ? xp[i] : xp[c * frames + i];
          if (s > 1.0f) s = 1.0f;
          if (s < -1.0f) s = -1.0f;
          pcm[static_cast<size_t>(i * ch + c)] = static_cast<int16_t>(std::lrintf(s * 32767.0f));
        }
      }
      std::fwrite(pcm.data(), sizeof(int16_t), pcm.size(), f);
      std::fclose(f);
      return true;
   }()"))

  ;; Dependency-free binary WAV reader (16-bit PCM & 32-bit float; packs sample_rate into first
  ;; element of a 1D metadata header or returns [C, N] with sr queried separately)
  ((%audio-wav-info-native (path string) -> int64)
   (c-inline "[&]() -> int64_t {
      std::FILE* f = std::fopen(v_path.c_str(), \"rb\");
      if (!f) throw litorch::LispError(\"audio-load: cannot open '\" + v_path + \"'\");
      uint8_t hdr[12];
      if (std::fread(hdr, 1, 12, f) != 12 || std::memcmp(hdr, \"RIFF\", 4) != 0 || std::memcmp(hdr + 8, \"WAVE\", 4) != 0) {
        std::fclose(f);
        throw litorch::LispError(\"audio-load: not a valid RIFF/WAVE file: \" + v_path);
      }
      auto r32 = [](const uint8_t* b) -> uint32_t {
        return uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
      };
      int64_t sr = 0;
      uint8_t chdr[8];
      while (std::fread(chdr, 1, 8, f) == 8) {
        uint32_t csz = r32(chdr + 4);
        if (std::memcmp(chdr, \"fmt \", 4) == 0 && csz >= 16) {
          std::vector<uint8_t> fmt(csz);
          if (std::fread(fmt.data(), 1, csz, f) == csz) sr = static_cast<int64_t>(r32(fmt.data() + 4));
          break;
        }
        std::fseek(f, static_cast<long>(csz + (csz & 1)), SEEK_CUR);
      }
      std::fclose(f);
      if (sr <= 0) throw litorch::LispError(\"audio-load: missing fmt chunk in \" + v_path);
      return sr;
   }()"))

  ((%audio-wav-read-native (path string) -> tensor)
   (c-inline "[&]() -> torch::Tensor {
      std::FILE* f = std::fopen(v_path.c_str(), \"rb\");
      if (!f) throw litorch::LispError(\"audio-load: cannot open '\" + v_path + \"'\");
      uint8_t hdr[12];
      if (std::fread(hdr, 1, 12, f) != 12 || std::memcmp(hdr, \"RIFF\", 4) != 0 || std::memcmp(hdr + 8, \"WAVE\", 4) != 0) {
        std::fclose(f);
        throw litorch::LispError(\"audio-load: not a valid RIFF/WAVE file: \" + v_path);
      }
      auto r16 = [](const uint8_t* b) -> uint16_t { return uint16_t(b[0]) | (uint16_t(b[1]) << 8); };
      auto r32 = [](const uint8_t* b) -> uint32_t {
        return uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
      };
      uint16_t fmt_tag = 0, ch = 0, bits = 0;
      std::vector<uint8_t> raw;
      uint8_t chdr[8];
      while (std::fread(chdr, 1, 8, f) == 8) {
        uint32_t csz = r32(chdr + 4);
        if (std::memcmp(chdr, \"fmt \", 4) == 0 && csz >= 16) {
          std::vector<uint8_t> fmt(csz);
          if (std::fread(fmt.data(), 1, csz, f) != csz) break;
          fmt_tag = r16(fmt.data());
          ch = r16(fmt.data() + 2);
          bits = r16(fmt.data() + 14);
          if (csz & 1) std::fseek(f, 1, SEEK_CUR);
        } else if (std::memcmp(chdr, \"data\", 4) == 0) {
          raw.resize(csz);
          if (std::fread(raw.data(), 1, csz, f) != csz) raw.clear();
          break;
        } else {
          std::fseek(f, static_cast<long>(csz + (csz & 1)), SEEK_CUR);
        }
      }
      std::fclose(f);
      if (ch == 0 || raw.empty()) throw litorch::LispError(\"audio-load: empty or invalid WAV data\");
      int64_t bps = bits / 8;
      int64_t frames = static_cast<int64_t>(raw.size()) / (ch * bps);
      torch::Tensor out = (ch == 1) ? torch::empty({frames}, torch::kFloat32)
                                    : torch::empty({ch, frames}, torch::kFloat32);
      float* op = out.data_ptr<float>();
      for (int64_t i = 0; i < frames; ++i) {
        for (int64_t c = 0; c < ch; ++c) {
          size_t off = static_cast<size_t>((i * ch + c) * bps);
          float val = 0.0f;
          if (fmt_tag == 1 && bits == 16) {
            int16_t s = static_cast<int16_t>(r16(raw.data() + off));
            val = static_cast<float>(s) / 32768.0f;
          } else if (fmt_tag == 3 && bits == 32) {
            std::memcpy(&val, raw.data() + off, 4);
          } else if (fmt_tag == 1 && bits == 8) {
            val = (static_cast<float>(raw[off]) - 128.0f) / 128.0f;
          } else {
            throw litorch::LispError(\"audio-load: unsupported WAV format (only 8/16-bit PCM and 32-bit float supported)\");
          }
          if (ch == 1) op[i] = val;
          else op[c * frames + i] = val;
        }
      }
      return out;
   }()"))

  ;; Streaming raw 16-bit signed little-endian PCM reader from `byte-offset` to EOF.
  ;; Returns float32 tensor [N] (mono) or [C, N] (multi-channel) in [-1, 1], or empty [0].
  ((%audio-pcm-read-s16-native (path string) (byte-offset int64) (channels int64) -> tensor)
   (c-inline "[&]() -> torch::Tensor {
      int64_t ch = std::max<int64_t>(1, v_channels);
      std::FILE* f = std::fopen(v_path.c_str(), \"rb\");
      if (!f) return torch::empty({0}, torch::kFloat32);
      std::fseek(f, 0, SEEK_END);
      int64_t fsz = static_cast<int64_t>(std::ftell(f));
      if (fsz <= v_byte_offset) {
        std::fclose(f);
        return torch::empty({0}, torch::kFloat32);
      }
      int64_t frame_bytes = ch * 2;
      int64_t avail = fsz - v_byte_offset;
      int64_t frames = avail / frame_bytes;
      if (frames <= 0) {
        std::fclose(f);
        return torch::empty({0}, torch::kFloat32);
      }
      int64_t to_read = frames * frame_bytes;
      std::vector<uint8_t> raw(static_cast<size_t>(to_read));
      std::fseek(f, static_cast<long>(v_byte_offset), SEEK_SET);
      size_t got = std::fread(raw.data(), 1, static_cast<size_t>(to_read), f);
      std::fclose(f);
      frames = static_cast<int64_t>(got) / frame_bytes;
      if (frames <= 0) return torch::empty({0}, torch::kFloat32);
      torch::Tensor out = (ch == 1) ? torch::empty({frames}, torch::kFloat32)
                                    : torch::empty({ch, frames}, torch::kFloat32);
      float* op = out.data_ptr<float>();
      for (int64_t i = 0; i < frames; ++i) {
        for (int64_t c = 0; c < ch; ++c) {
          size_t off = static_cast<size_t>((i * ch + c) * 2);
          int16_t s = static_cast<int16_t>(uint16_t(raw[off]) | (uint16_t(raw[off + 1]) << 8));
          float val = static_cast<float>(s) / 32768.0f;
          if (ch == 1) op[i] = val;
          else op[c * frames + i] = val;
        }
      }
      return out;
   }()"))

  ;; macOS CoreAudio input device enumeration ("uid\tname\n...")
  ((%audio-macos-input-devices-native -> string)
   (c-inline "[&]() -> std::string {
#ifdef __APPLE__
      AudioObjectPropertyAddress addr_devs = {
        kAudioHardwarePropertyDevices,
        kAudioObjectPropertyScopeGlobal,
        static_cast<AudioObjectPropertyElement>(0)
      };
      UInt32 data_sz = 0;
      if (AudioObjectGetPropertyDataSize(kAudioObjectSystemObject, &addr_devs, 0, nullptr, &data_sz) != noErr || data_sz == 0) {
        return std::string(\"\");
      }
      size_t n_devs = data_sz / sizeof(AudioDeviceID);
      std::vector<AudioDeviceID> devs(n_devs);
      if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &addr_devs, 0, nullptr, &data_sz, devs.data()) != noErr) {
        return std::string(\"\");
      }
      std::string out;
      for (AudioDeviceID dev : devs) {
        AudioObjectPropertyAddress addr_cfg = {
          kAudioDevicePropertyStreamConfiguration,
          kAudioDevicePropertyScopeInput,
          static_cast<AudioObjectPropertyElement>(0)
        };
        UInt32 cfg_sz = 0;
        if (AudioObjectGetPropertyDataSize(dev, &addr_cfg, 0, nullptr, &cfg_sz) != noErr || cfg_sz == 0) continue;
        std::vector<uint8_t> cfg_buf(cfg_sz);
        auto* abl = reinterpret_cast<AudioBufferList*>(cfg_buf.data());
        if (AudioObjectGetPropertyData(dev, &addr_cfg, 0, nullptr, &cfg_sz, abl) != noErr) continue;
        UInt32 in_ch = 0;
        for (UInt32 b = 0; b < abl->mNumberBuffers; ++b) in_ch += abl->mBuffers[b].mNumberChannels;
        if (in_ch == 0) continue;

        AudioObjectPropertyAddress addr_uid = {
          kAudioDevicePropertyDeviceUID,
          kAudioObjectPropertyScopeGlobal,
          static_cast<AudioObjectPropertyElement>(0)
        };
        CFStringRef uid_cf = nullptr;
        UInt32 uid_sz = sizeof(uid_cf);
        std::string uid;
        if (AudioObjectGetPropertyData(dev, &addr_uid, 0, nullptr, &uid_sz, &uid_cf) == noErr && uid_cf) {
          uid = lt_cfstring_to_utf8(uid_cf);
          CFRelease(uid_cf);
        }

        AudioObjectPropertyAddress addr_name = {
          kAudioObjectPropertyName,
          kAudioObjectPropertyScopeGlobal,
          static_cast<AudioObjectPropertyElement>(0)
        };
        CFStringRef name_cf = nullptr;
        UInt32 name_sz = sizeof(name_cf);
        std::string name;
        if (AudioObjectGetPropertyData(dev, &addr_name, 0, nullptr, &name_sz, &name_cf) == noErr && name_cf) {
          name = lt_cfstring_to_utf8(name_cf);
          CFRelease(name_cf);
        }
        if (!uid.empty() && !name.empty()) {
          if (!out.empty()) out.push_back('\\n');
          out += uid + \"\\t\" + name;
        }
      }
      return out;
#else
      return std::string(\"\");
#endif
   }()"))

  ;; Start native macOS CoreAudio / AudioToolbox microphone capture stream
  ((%audio-macos-cap-start-native (sr int64) (channels int64) (device string) -> int64)
   (c-inline "[&]() -> int64_t {
#ifdef __APPLE__
      int64_t sr = std::max<int64_t>(4000, v_sr);
      int64_t ch = std::max<int64_t>(1, v_channels);
      auto sess = std::make_shared<LtMacAudioCap>();
      sess->sr = sr;
      sess->channels = ch;

      AudioStreamBasicDescription fmt{};
      fmt.mSampleRate       = static_cast<Float64>(sr);
      fmt.mFormatID         = kAudioFormatLinearPCM;
      fmt.mFormatFlags      = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
      fmt.mFramesPerPacket  = 1;
      fmt.mChannelsPerFrame = static_cast<UInt32>(ch);
      fmt.mBitsPerChannel   = 32;
      fmt.mBytesPerFrame    = static_cast<UInt32>(ch * sizeof(float));
      fmt.mBytesPerPacket   = fmt.mBytesPerFrame;

      OSStatus st = AudioQueueNewInput(&fmt, lt_aq_input_cb, sess.get(), nullptr, nullptr, 0, &sess->queue);
      if (st != noErr || !sess->queue) {
        throw litorch::LispError(\"audio-capture-start: CoreAudio AudioQueueNewInput failed (OSStatus=\" + std::to_string(st) + \")\");
      }

      if (!v_device.empty() && v_device != \"default\") {
        CFStringRef uid_cf = CFStringCreateWithCString(kCFAllocatorDefault, v_device.c_str(), kCFStringEncodingUTF8);
        if (uid_cf) {
          OSStatus dev_st = AudioQueueSetProperty(sess->queue, kAudioQueueProperty_CurrentDevice, &uid_cf, sizeof(uid_cf));
          CFRelease(uid_cf);
          if (dev_st != noErr) {
            AudioQueueDispose(sess->queue, true);
            throw litorch::LispError(\"audio-capture-start: failed to select CoreAudio device '\" + v_device + \"' (OSStatus=\" + std::to_string(dev_st) + \")\");
          }
        }
      }

      sess->running.store(true);
      UInt32 frames_per_buf = static_cast<UInt32>(std::max<int64_t>(256, sr / 50));
      UInt32 buf_bytes = frames_per_buf * fmt.mBytesPerFrame;
      for (int i = 0; i < 4; ++i) {
        AudioQueueBufferRef buf = nullptr;
        st = AudioQueueAllocateBuffer(sess->queue, buf_bytes, &buf);
        if (st != noErr || !buf) {
          sess->running.store(false);
          AudioQueueDispose(sess->queue, true);
          throw litorch::LispError(\"audio-capture-start: AudioQueueAllocateBuffer failed (OSStatus=\" + std::to_string(st) + \")\");
        }
        AudioQueueEnqueueBuffer(sess->queue, buf, 0, nullptr);
      }

      st = AudioQueueStart(sess->queue, nullptr);
      if (st != noErr) {
        sess->running.store(false);
        AudioQueueDispose(sess->queue, true);
        throw litorch::LispError(\"audio-capture-start: CoreAudio AudioQueueStart failed (OSStatus=\" + std::to_string(st) + \" — check macOS Microphone permissions)\");
      }

      std::lock_guard<std::mutex> lk(g_mac_cap_mu);
      int64_t id = g_mac_cap_next_id++;
      g_mac_caps[id] = sess;
      return id;
#else
      (void)v_sr; (void)v_channels; (void)v_device;
      throw litorch::LispError(\"CoreAudio capture is only available on macOS\");
#endif
   }()"))

  ((%audio-macos-cap-read-native (id int64) -> tensor)
   (c-inline "[&]() -> torch::Tensor {
#ifdef __APPLE__
      std::shared_ptr<LtMacAudioCap> sess;
      {
        std::lock_guard<std::mutex> lk(g_mac_cap_mu);
        auto it = g_mac_caps.find(v_id);
        if (it == g_mac_caps.end()) return torch::empty({0}, torch::kFloat32);
        sess = it->second;
      }
      std::vector<float> chunk;
      {
        std::lock_guard<std::mutex> lk(sess->mu);
        chunk.swap(sess->pending);
      }
      return lt_interleaved_to_tensor(chunk, sess->channels);
#else
      (void)v_id;
      return torch::empty({0}, torch::kFloat32);
#endif
   }()"))

  ((%audio-macos-cap-alive-native (id int64) -> bool)
   (c-inline "[&]() -> bool {
#ifdef __APPLE__
      std::lock_guard<std::mutex> lk(g_mac_cap_mu);
      auto it = g_mac_caps.find(v_id);
      return it != g_mac_caps.end() && it->second->running.load(std::memory_order_relaxed);
#else
      (void)v_id;
      return false;
#endif
   }()"))

  ((%audio-macos-cap-stop-native (id int64) -> tensor)
   (c-inline "[&]() -> torch::Tensor {
#ifdef __APPLE__
      std::shared_ptr<LtMacAudioCap> sess;
      {
        std::lock_guard<std::mutex> lk(g_mac_cap_mu);
        auto it = g_mac_caps.find(v_id);
        if (it == g_mac_caps.end()) return torch::empty({0}, torch::kFloat32);
        sess = it->second;
        g_mac_caps.erase(it);
      }
      sess->running.store(false);
      if (sess->queue) {
        AudioQueueStop(sess->queue, true);
        AudioQueueDispose(sess->queue, true);
        sess->queue = nullptr;
      }
      std::vector<float> tail;
      {
        std::lock_guard<std::mutex> lk(sess->mu);
        tail.swap(sess->pending);
      }
      return lt_interleaved_to_tensor(tail, sess->channels);
#else
      (void)v_id;
      return torch::empty({0}, torch::kFloat32);
#endif
   }()"))

  ((%audio-sleep-ms-native (ms int64) -> bool)
   (c-inline "[&]() -> bool {
#ifdef __APPLE__
      std::this_thread::sleep_for(std::chrono::milliseconds(std::max<int64_t>(1, v_ms)));
#else
      (void)v_ms;
#endif
      return true;
   }()")))

;; ==================== 2. Audio I/O, Playback & Utilities ====================

(define (audio-load path)
  "Load a WAV file (8/16-bit PCM or 32-bit float) and return (list waveform sample-rate).
Waveform is a float32 tensor in [-1, 1] of shape [N] (mono) or [C, N] (multi-channel)."
  (let ((sr (%audio-wav-info-native path))
        (x  (%audio-wav-read-native path)))
    (list x sr)))

(define (audio-save! sig sr path)
  "Save a 1D [N] or 2D [C, N] float32 waveform tensor to a 16-bit PCM WAV file at `path`."
  (%audio-wav-write-native sig sr path))

(define (audio-play sig sr)
  "Play waveform tensor at sample rate `sr` via macOS `afplay`, PulseAudio (`paplay`), or ALSA (`aplay`)."
  (let ((tmp (format "~a/litorch_audio_play_~a.wav"
                     (system-temp-dir)
                     (inexact->exact (floor (* 1000.0 (time-ms)))))))
    (try
      (begin
        (audio-save! sig sr tmp)
        (let* ((res (if (eq? (os-platform) 'macos)
                        (exec-argv (list "afplay" tmp))
                        (let ((r1 (try (exec-argv (list "paplay" tmp)) (catch _ (list 127 "")))))
                          (if (= (car r1) 0) r1 (exec-argv (list "aplay" "-q" tmp)))))))
          (remove-path! tmp)
          (unless (= (car res) 0)
            (println (format "audio-play failed (exit ~a): ~a" (car res) (cadr res))))
          (= (car res) 0)))
      (catch err
        (remove-path! tmp)
        (error err)))))

(define (audio-read-pcm-s16 path . rest)
  "Read raw 16-bit signed little-endian PCM bytes from `path` starting at optional `[byte-offset=0]`
and `[channels=1]`. Returns a float32 tensor `[N]` (mono) or `[C, N]` in `[-1, 1]` (or empty `[0]`)."
  (let ((byte-off (if (>= (length rest) 1) (car rest) 0))
        (channels (if (>= (length rest) 2) (cadr rest) 1)))
    (%audio-pcm-read-s16-native path byte-off channels)))

(define (%audio-split-char str ch)
  (let ((n (string-length str)))
    (let loop ((i 0) (start 0) (acc '()))
      (cond
        ((>= i n) (reverse (cons (substring str start n) acc)))
        ((eq? (string-ref str i) ch)
         (loop (+ i 1) (+ i 1) (cons (substring str start i) acc)))
        (else (loop (+ i 1) start acc))))))

(define (%audio-str-contains? hay needle)
  (let ((nh (string-length hay)) (nn (string-length needle)))
    (let loop ((i 0))
      (cond ((> (+ i nn) nh) #f)
            ((string=? (substring hay i (+ i nn)) needle) #t)
            (else (loop (+ i 1)))))))

(define (audio-input-devices)
  "Return available audio input devices as a list of `(device-id . friendly-label)` pairs.
Always includes `(\"default\" . \"System Default Microphone\")` first.
Enumerates native CoreAudio input devices on macOS and PipeWire/PulseAudio sources on Linux."
  (let ((base (list (cons "default" "System Default Microphone"))))
    (if (eq? (os-platform) 'macos)
        (try
          (let ((raw (%audio-macos-input-devices-native)))
            (if (= (string-length raw) 0)
                base
                (let* ((lines (%audio-split-char raw #\newline))
                       (parsed
                         (let loop ((ls lines) (acc '()))
                           (if (null? ls)
                               (reverse acc)
                               (let ((cols (%audio-split-char (car ls) #\tab)))
                                 (if (< (length cols) 2)
                                     (loop (cdr ls) acc)
                                     (loop (cdr ls)
                                           (cons (cons (car cols) (string-append "[Mic] " (cadr cols)))
                                                 acc))))))))
                  (append base parsed))))
          (catch _ base))
        (try
          (let ((res (exec-argv (list "pactl" "list" "short" "sources"))))
            (if (not (= (car res) 0))
                base
                (let* ((lines (%audio-split-char (cadr res) #\newline))
                       (parsed
                         (let loop ((ls lines) (mics '()) (mons '()))
                           (if (null? ls)
                               (append (reverse mics) (reverse mons))
                               (let* ((ln (car ls))
                                      (cols (%audio-split-char ln #\tab)))
                                 (if (< (length cols) 2)
                                     (loop (cdr ls) mics mons)
                                     (let* ((dev (cadr cols))
                                            (is-mon? (%audio-str-contains? dev ".monitor"))
                                            (tag (if is-mon? "[Monitor] " "[Mic] "))
                                            (short (if (> (string-length dev) 56)
                                                       (string-append (substring dev 0 53) "...")
                                                       dev))
                                            (entry (cons dev (string-append tag short))))
                                       (if is-mon?
                                           (loop (cdr ls) mics (cons entry mons))
                                           (loop (cdr ls) (cons entry mics) mons)))))))))
                  (append base parsed))))
          (catch _ base)))))

(define %audio-os-mod #f)
(define (%audio-os!)
  (unless %audio-os-mod
    (set! %audio-os-mod (import-module "os")))
  %audio-os-mod)

(define (audio-capture-start . rest)
  "Start non-blocking live microphone capture and return a capture handle.
Usage: `(audio-capture-start [sr=16000] [channels=1] [device=\"default\"])`
On macOS, streams directly in-process via native CoreAudio / AudioToolbox (`AudioQueueNewInput`)
with zero external CLI dependencies. On Linux, streams via `parec` or `arecord`."
  (let* ((sr       (if (>= (length rest) 1) (car rest) 16000))
         (channels (if (>= (length rest) 2) (cadr rest) 1))
         (device0  (if (>= (length rest) 3) (caddr rest) "default"))
         (device   (if (and (string? device0) (> (string-length device0) 0)) device0 "default")))
    (if (eq? (os-platform) 'macos)
        (let ((id (%audio-macos-cap-start-native sr channels device)))
          (make-dict 'backend 'coreaudio 'id id 'sr sr 'channels channels 'device device))
        (let* ((os-m     (%audio-os!))
               (spawn-fn (module-ref os-m 'spawn))
               (sr-s     (format "~a" sr))
               (ch-s     (format "~a" channels))
               (use-dev? (not (string=? device "default")))
               (pcm-path (format "~a/litorch_live_cap_~a.pcm"
                                 (system-temp-dir)
                                 (inexact->exact (floor (* 1000.0 (time-ms))))))
               (proc     (try
                           (spawn-fn (append (list "parec" "--raw" "--format=s16le"
                                                   (string-append "--rate=" sr-s)
                                                   (string-append "--channels=" ch-s)
                                                   "--latency-msec=25")
                                             (if use-dev? (list "-d" device) '())
                                             (list pcm-path))
                                     'stdin #f 'stdout #f 'stderr #t)
                           (catch _
                             (spawn-fn (append (list "arecord" "-q" "-t" "raw" "-f" "S16_LE"
                                                     "-r" sr-s "-c" ch-s)
                                               (if use-dev? (list "-D" device) '())
                                               (list pcm-path))
                                       'stdin #f 'stdout #f 'stderr #t)))))
          (make-dict 'backend 'pcm-proc 'proc proc 'file pcm-path 'byte-offset 0
                     'sr sr 'channels channels 'device device)))))

(define (audio-capture-read cap)
  "Drain and return newly captured audio samples since the previous call as a `float32` tensor
(`[N]` for mono, `[C, N]` for multi-channel, or empty `[0]` if no new samples arrived yet)."
  (if (eq? (dict-ref cap 'backend) 'coreaudio)
      (%audio-macos-cap-read-native (dict-ref cap 'id))
      (let ((path (dict-ref cap 'file))
            (off  (dict-ref cap 'byte-offset))
            (ch   (dict-ref cap 'channels)))
        (if (and path (file-exists? path))
            (let* ((chunk (audio-read-pcm-s16 path off ch))
                   (frames (if (= ch 1) (chunk 'numel) (if (= (chunk 'numel) 0) 0 (chunk 'size 1)))))
              (when (> frames 0)
                (dict-set! cap 'byte-offset (+ off (* frames ch 2))))
              chunk)
            (tensor-empty '(0) 'dtype 'float32)))))

(define (audio-capture-alive? cap)
  "Return `#t` while the live capture session `cap` is actively running."
  (if (eq? (dict-ref cap 'backend) 'coreaudio)
      (%audio-macos-cap-alive-native (dict-ref cap 'id))
      (let ((p (dict-ref cap 'proc #f)))
        (and p (try (p 'alive?) (catch _ #f))))))

(define (audio-capture-stop! cap)
  "Stop live microphone capture session `cap`, clean up OS handles / temporary files,
and return any remaining unread audio samples as a `float32` tensor."
  (if (eq? (dict-ref cap 'backend) 'coreaudio)
      (%audio-macos-cap-stop-native (dict-ref cap 'id))
      (let ((p    (dict-ref cap 'proc #f))
            (path (dict-ref cap 'file #f))
            (off  (dict-ref cap 'byte-offset 0))
            (ch   (dict-ref cap 'channels 1)))
        (when p
          (try (p 'terminate!) (catch _ #f))
          (try (p 'wait 0.4)   (catch _ #f))
          (when (try (p 'alive?) (catch _ #f))
            (try (p 'kill! 'SIGKILL) (catch _ #f))
            (try (p 'wait 0.2)       (catch _ #f)))
          (dict-set! cap 'proc #f))
        (let ((tail (if (and path (file-exists? path))
                        (audio-read-pcm-s16 path off ch)
                        (tensor-empty '(0) 'dtype 'float32))))
          (when (and path (file-exists? path))
            (try (remove-path! path) (catch _ #f)))
          (dict-set! cap 'file #f)
          tail))))

(define (audio-record dur-sec . rest)
  "Record `dur-sec` seconds of audio from the microphone into a float32 tensor in `[-1, 1]`.
Usage: `(audio-record dur-sec [sr=16000] [channels=1] [device=#f])`
Uses native CoreAudio (`AudioQueueNewInput`) on macOS, or PulseAudio/PipeWire (`parec`) / ALSA (`arecord`) on Linux."
  (let* ((sr       (if (>= (length rest) 1) (car rest) 16000))
         (channels (if (>= (length rest) 2) (cadr rest) 1))
         (device   (if (>= (length rest) 3) (caddr rest) #f))
         (n-target (max 1 (inexact->exact (round (* dur-sec sr))))))
    (if (eq? (os-platform) 'macos)
        (let* ((dev-str (if (and (string? device) (> (string-length device) 0)) device "default"))
               (cap     (audio-capture-start sr channels dev-str))
               (end-ms  (+ (time-ms) (* (+ dur-sec 0.08) 1000.0)))
               (chunks  '())
               (got     0))
          (try
            (begin
              (let loop ()
                (when (and (< got n-target) (< (time-ms) end-ms))
                  (%audio-sleep-ms-native 20)
                  (let* ((c  (audio-capture-read cap))
                         (nf (if (= channels 1) (c 'numel) (if (= (c 'numel) 0) 0 (c 'size 1)))))
                    (when (> nf 0)
                      (set! chunks (cons c chunks))
                      (set! got (+ got nf))))
                  (loop)))
              (let* ((tail (audio-capture-stop! cap))
                     (nt   (if (= channels 1) (tail 'numel) (if (= (tail 'numel) 0) 0 (tail 'size 1)))))
                (when (> nt 0)
                  (set! chunks (cons tail chunks))
                  (set! got (+ got nt)))
                (when (= got 0)
                  (error "audio-record: captured 0 samples from CoreAudio microphone (check macOS Microphone permissions)"))
                (let ((wav (tensor-cat (reverse chunks) (if (= channels 1) 0 1))))
                  (if (= channels 1)
                      (if (> (wav 'size 0) n-target) (wav [:n-target]) wav)
                      (if (> (wav 'size 1) n-target) (wav [:, :n-target]) wav)))))
            (catch err
              (try (audio-capture-stop! cap) (catch _ #f))
              (error err))))
        (let* ((tmp      (format "~a/litorch_audio_rec_~a.pcm"
                                 (system-temp-dir)
                                 (inexact->exact (floor (* 1000.0 (time-ms))))))
               (sr-s     (format "~a" sr))
               (ch-s     (format "~a" channels))
               (dur-s    (format "~a" (+ dur-sec 0.15)))
               (use-dev? (and (string? device) (> (string-length device) 0) (not (string=? device "default")))))
          (try
            (begin
              (let* ((parec-args (append (list "timeout" "-s" "INT" dur-s
                                               "parec" "--raw" "--format=s16le"
                                               (string-append "--rate=" sr-s)
                                               (string-append "--channels=" ch-s)
                                               "--latency-msec=25")
                                         (if use-dev? (list "-d" device) '())
                                         (list tmp)))
                     (r1 (try (exec-argv parec-args) (catch _ (list 127 ""))))
                     (r  (if (or (= (car r1) 0) (= (car r1) 124) (= (car r1) 130))
                             r1
                             (exec-argv (append (list "arecord" "-q" "-t" "raw" "-f" "S16_LE"
                                                      "-r" sr-s "-c" ch-s
                                                      "-d" (format "~a" (max 1 (inexact->exact (ceiling dur-sec)))))
                                                (if use-dev? (list "-D" device) '())
                                                (list tmp))))))
                (let ((wav (audio-read-pcm-s16 tmp 0 channels)))
                  (remove-path! tmp)
                  (when (= (wav 'numel) 0)
                    (error (format "audio-record: captured 0 samples (backend exit ~a: ~a)" (car r) (cadr r))))
                  (if (= channels 1)
                      (if (> (wav 'size 0) n-target) (wav [:n-target]) wav)
                      (if (> (wav 'size 1) n-target) (wav [:, :n-target]) wav)))))
            (catch err
              (when (file-exists? tmp) (remove-path! tmp))
              (error err)))))))

(define (audio-to-mono x)
  "Convert stereo/multi-channel [C, N] waveform to mono [N] by channel averaging."
  (if (= (x 'ndim) 1) x (tensor-mean x 0)))

(define (audio-normalize x . rest)
  "Peak-normalize waveform to target peak amplitude (default 0.95)."
  (let* ((peak (if (null? rest) 0.95 (car rest)))
         (mx   (((abs x) 'max) 'item)))
    (if (> mx 1e-8) (* x (/ peak mx)) x)))

(define (audio-rms x)
  "Root-mean-square amplitude of waveform tensor."
  ((sqrt (tensor-mean (** (x 'to 'float32) 2))) 'item))

(define (audio-db x . rest)
  "Convert amplitude tensor or scalar to decibels: 20 * log10(|x| + eps)."
  (let ((eps (if (null? rest) 1e-8 (car rest))))
    (* 20.0 (/ (log (+ (abs x) eps)) (log 10.0)))))

(define (audio-from-db db)
  "Convert decibels back to linear amplitude: 10^(db / 20)."
  (** 10.0 (/ db 20.0)))

(define (audio-zcr x)
  "Zero-crossing rate of a 1D waveform tensor (fraction of adjacent sign changes)."
  (let* ((s (>= x 0.0))
         (diff (!= (s [:-1]) (s [1:]))))
    ((tensor-mean (diff 'to 'float32)) 'item)))

(define (audio-preemphasis x . rest)
  "First-order pre-emphasis filter: y[n] = x[n] - coef * x[n-1] (default coef = 0.97)."
  (let* ((coef (if (null? rest) 0.97 (car rest)))
         (x1   (audio-to-mono (x 'to 'float32)))
         (prev (nn-pad (x1 [:-1]) '(1 0) 'constant 0.0)))
    (- x1 (* coef prev))))

(define (audio-deemphasis x . rest)
  "Inverse of pre-emphasis: y[n] = x[n] + coef * y[n-1] (default coef = 0.97)."
  (let ((coef (if (null? rest) 0.97 (car rest))))
    (audio-lfilter '(1.0) (list 1.0 (- coef)) x)))

(define (audio-resample x orig-sr new-sr)
  "Resample 1D waveform from `orig-sr` to `new-sr` with anti-aliasing lowpass when downsampling."
  (if (= orig-sr new-sr)
      x
      (let* ((x1     (audio-to-mono (x 'to 'float32)))
             ;; Anti-alias filter before downsampling
             (xf     (if (< new-sr orig-sr)
                         (audio-lowpass x1 orig-sr (* 0.45 new-sr))
                         x1))
             (n      (xf 'numel))
             (new-n  (max 1 (inexact->exact (round (* n (/ (exact->inexact new-sr) orig-sr))))))
             ;; Use 2D bilinear interpolate on [1, 1, 1, N] -> [1, 1, 1, new-n]
             (x4     (xf 'reshape (list 1 1 1 n)))
             (out4   (nn-interpolate x4 (list 1 new-n) 'bilinear #f)))
        (out4 'reshape (list new-n)))))

;; ==================== 3. Synthesis & Test Signals ====================

(define (audio-sine freq dur sr . rest)
  "Generate a pure sine wave tensor of frequency `freq` Hz, duration `dur` s, sample rate `sr`, optional [amp=1.0] [phase=0.0]."
  (let* ((amp   (if (>= (length rest) 1) (car rest) 1.0))
         (phase (if (>= (length rest) 2) (cadr rest) 0.0))
         (n     (max 1 (inexact->exact (round (* dur sr)))))
         (t     (/ (tensor-arange n 'dtype 'float32) (exact->inexact sr))))
    (* amp (sin (+ (* %audio-2pi freq t) phase)))))

(define (audio-chirp f0 f1 dur sr . rest)
  "Generate a linear (default) or logarithmic ('log) frequency sweep from `f0` to `f1` Hz."
  (let* ((mode (if (null? rest) 'linear (car rest)))
         (n    (max 1 (inexact->exact (round (* dur sr)))))
         (t    (/ (tensor-arange n 'dtype 'float32) (exact->inexact sr))))
    (if (eq? mode 'log)
        (let ((k (** (/ f1 f0) (/ 1.0 dur))))
          (sin (* %audio-2pi f0 (/ (- (** k t) 1.0) (log k)))))
        (let ((rate (/ (- f1 f0) dur)))
          (sin (* %audio-2pi (+ (* f0 t) (* 0.5 rate (** t 2)))))))))

(define (audio-sawtooth freq dur sr . rest)
  "Generate a band-limited additive sawtooth wave (rich harmonics, ideal for CQT/LPC/PSOLA tests)."
  (let* ((amp  (if (null? rest) 0.8 (car rest)))
         (n    (max 1 (inexact->exact (round (* dur sr)))))
         (t    (/ (tensor-arange n 'dtype 'float32) (exact->inexact sr)))
         (maxh (max 1 (min 40 (inexact->exact (floor (/ (* 0.45 sr) freq))))))
         (acc  (tensor-zeros (list n) 'dtype 'float32)))
    (for (k 1 maxh)
      (set! acc (+ acc (* (/ (if (odd? k) 1.0 -1.0) k)
                          (sin (* %audio-2pi k freq t))))))
    (* amp (/ 2.0 %audio-pi) acc)))

(define (audio-pulse-train freq dur sr . rest)
  "Generate a band-limited periodic impulse/glottal pulse train at `freq` Hz (fundamental + harmonics)."
  (let* ((amp  (if (null? rest) 0.8 (car rest)))
         (n    (max 1 (inexact->exact (round (* dur sr)))))
         (t    (/ (tensor-arange n 'dtype 'float32) (exact->inexact sr)))
         (maxh (max 1 (min 40 (inexact->exact (floor (/ (* 0.45 sr) freq))))))
         (acc  (tensor-zeros (list n) 'dtype 'float32)))
    (for (k 1 maxh)
      (set! acc (+ acc (cos (* %audio-2pi k freq t)))))
    (audio-normalize acc amp)))

(define (audio-white-noise dur sr . rest)
  "Generate Gaussian white noise tensor with std `amp` (default 0.25)."
  (let* ((amp (if (null? rest) 0.25 (car rest)))
         (n   (max 1 (inexact->exact (round (* dur sr))))))
    (* amp (tensor-randn (list n) 'dtype 'float32))))

(define (audio-pink-noise dur sr . rest)
  "Generate 1/f pink noise via spectral shaping."
  (let* ((amp   (if (null? rest) 0.5 (car rest)))
         (w     (audio-white-noise dur sr 1.0))
         (n     (w 'numel))
         (spec  (fft-rfft w))
         (nf    (spec 'numel))
         (scale (/ 1.0 (sqrt (+ (tensor-arange nf 'dtype 'float32) 1.0))))
         (pink  (fft-irfft (* spec scale) n)))
    (audio-normalize pink amp)))

(define (audio-adsr n sr a d s r)
  "Generate an ADSR envelope of length `n` samples (a, d, r in seconds; s in [0, 1])."
  (let* ((na  (max 1 (inexact->exact (round (* a sr)))))
         (nd  (max 1 (inexact->exact (round (* d sr)))))
         (nr  (max 1 (inexact->exact (round (* r sr)))))
         (ns  (max 0 (- n na nd nr)))
         (ea  (tensor-linspace 0.0 1.0 na 'dtype 'float32))
         (ed  (tensor-linspace 1.0 s nd 'dtype 'float32))
         (es  (tensor-full (list ns) s 'dtype 'float32))
         (er  (tensor-linspace s 0.0 nr 'dtype 'float32))
         (env (tensor-cat (list ea ed es er) 0)))
    (if (>= (env 'numel) n)
        (env [:n])
        (nn-pad env (list 0 (- n (env 'numel))) 'constant 0.0))))

;; ==================== 4. Windows & Framing ====================

(define (audio-window n . rest)
  "Create a 1D float32 window of length `n`. Optional [kind='hann ('hamming/'blackman/'bartlett/'rect)]."
  (let* ((kind (if (null? rest) 'hann (car rest)))
         (dev  (if (>= (length rest) 2) (cadr rest) 'cpu)))
    (cond
      ((<= n 1) (tensor-ones (list (max 1 n)) 'dtype 'float32 'device dev))
      ((eq? kind 'rect) (tensor-ones (list n) 'dtype 'float32 'device dev))
      (else
       (let ((k (/ (tensor-arange n 'dtype 'float32 'device dev) (exact->inexact (- n 1)))))
         (cond
           ((eq? kind 'hann)     (* 0.5 (- 1.0 (cos (* %audio-2pi k)))))
           ((eq? kind 'hamming)  (- 0.54 (* 0.46 (cos (* %audio-2pi k)))))
           ((eq? kind 'blackman) (+ (- 0.42 (* 0.5 (cos (* %audio-2pi k))))
                                    (* 0.08 (cos (* 2.0 %audio-2pi k)))))
           ((eq? kind 'bartlett) (- 1.0 (abs (- (* 2.0 k) 1.0))))
           (else (error (format "audio-window: unknown window kind ~s" kind)))))))))

(define (audio-frame x win-len hop-len . rest)
  "Zero-copy strided framing of 1D waveform `x` -> [num-frames, win-len] via `tensor-unfold`.
Optional [center?=#t] pads by win-len/2 on both sides."
  (let* ((center? (if (null? rest) #t (car rest)))
         (x1      (audio-to-mono (x 'to 'float32)))
         (xp      (if center?
                      (let* ((p (// win-len 2))
                             (m (if (< p (x1 'numel)) 'reflect 'constant)))
                        ((nn-pad (x1 'unsqueeze 0) (list p p) m) 'squeeze 0))
                      x1))
         (n       (xp 'numel))
         (xp2     (if (< n win-len)
                      (nn-pad xp (list 0 (- win-len n)) 'constant 0.0)
                      xp)))
    (tensor-unfold xp2 0 win-len hop-len)))

(define (audio-overlap-add frames win hop . rest)
  "Synthesize a 1D waveform from [T, win-len] frames via COLA window-normalized overlap-add."
  (let ((out-len (if (null? rest) 0 (car rest))))
    (%audio-overlap-add-native frames win hop out-len)))

;; ==================== 5. Digital Filters (FIR, IIR, RBJ Biquads) ====================

(define (audio-lfilter b a x)
  "Apply causal IIR/FIR rational filter H(z) = B(z)/A(z) to 1D waveform `x` (compiled C++ DF-II-T)."
  (let ((bt (if (tensor? b) b (tensor b 'dtype 'float64)))
        (at (if (tensor? a) a (tensor a 'dtype 'float64)))
        (x1 (audio-to-mono (x 'to 'float32))))
    (%audio-lfilter-native bt at x1)))

(define (audio-filtfilt b a x)
  "Zero-phase forward-backward IIR filtering (eliminates phase distortion; doubles filter order)."
  (let* ((x1  (audio-to-mono (x 'to 'float32)))
         (n   (x1 'numel))
         (pad (min (- n 1) (* 3 (max (if (tensor? b) (b 'numel) (length b))
                                     (if (tensor? a) (a 'numel) (length a))))))
         (xp  (if (> pad 0) ((nn-pad (x1 'unsqueeze 0) (list pad pad) 'reflect) 'squeeze 0) x1))
         (fwd (audio-lfilter b a xp))
         (rev (tensor-flip (audio-lfilter b a (tensor-flip fwd '(0))) '(0))))
    (if (> pad 0) (rev [pad:(- (rev 'numel) pad)]) rev)))

(define (audio-fir-lowpass num-taps cutoff-hz sr . rest)
  "Design a windowed-sinc FIR lowpass filter of `num-taps` (odd recommended) at `cutoff-hz`."
  (let* ((wkind (if (null? rest) 'hamming (car rest)))
         (fc    (/ (exact->inexact cutoff-hz) sr))
         (m     (/ (- num-taps 1.0) 2.0))
         (n     (- (tensor-arange num-taps 'dtype 'float32) m))
         ;; sinc(2 * fc * n) = sin(2*pi*fc*n) / (pi*n), with value 2*fc at n=0
         (ang   (* %audio-2pi fc n))
         (h0    (tensor-where (< (abs n) 1e-6)
                              (tensor-full (list num-taps) (* 2.0 fc) 'dtype 'float32)
                              (/ (sin ang) (* %audio-pi n))))
         (h     (* h0 (audio-window num-taps wkind))))
    (/ h (tensor-sum h))))

(define (audio-fir-highpass num-taps cutoff-hz sr . rest)
  "Design a spectral-inversion windowed-sinc FIR highpass filter (num-taps should be odd)."
  (let* ((taps (if (even? num-taps) (+ num-taps 1) num-taps))
         (lp   (apply audio-fir-lowpass taps cutoff-hz sr rest))
         (hp   (- lp))
         (mid  (// taps 2)))
    (hp [mid] (+ ((hp [mid]) 'item) 1.0))
    hp))

(define (audio-fir-bandpass num-taps f-lo f-hi sr . rest)
  "Design a windowed-sinc FIR bandpass filter passing [f-lo, f-hi] Hz."
  (let* ((taps (if (even? num-taps) (+ num-taps 1) num-taps))
         (lp-hi (apply audio-fir-lowpass taps f-hi sr rest))
         (lp-lo (apply audio-fir-lowpass taps f-lo sr rest)))
    (- lp-hi lp-lo)))

(define (audio-fir-filter h x)
  "Apply 1D FIR filter `h` to waveform `x` via fast PyTorch `nn-conv1d` (zero-phase centered)."
  (let* ((x1  (audio-to-mono (x 'to 'float32)))
         (dev (x1 'device))
         (ht  (((if (tensor? h) h (tensor h 'dtype 'float32)) 'to 'float32) 'to dev))
         (k   (ht 'numel))
         (pl  (// (- k 1) 2))
         (pr  (- (- k 1) pl))
         (xp  (nn-pad (x1 'reshape (list 1 1 (x1 'numel))) (list pl pr) 'reflect))
         ;; PyTorch conv1d is cross-correlation, so flip h for true convolution
         (w   ((tensor-flip ht '(0)) 'reshape (list 1 1 k)))
         (y   (nn-conv1d xp w #f 1 0)))
    (y 'reshape (list (x1 'numel)))))

;; RBJ Audio EQ Cookbook Biquad Designers -> (list b a)
(define (audio-biquad-lowpass fc sr . rest)
  "RBJ 2nd-order lowpass biquad coefficients (list b a). Optional [Q=0.7071]."
  (let* ((Q  (if (null? rest) 0.70710678 (car rest)))
         (w0 (* %audio-2pi (/ (exact->inexact fc) sr)))
         (cw (cos w0)) (sw (sin w0)) (al (/ sw (* 2.0 Q)))
         (b0 (/ (- 1.0 cw) 2.0)) (b1 (- 1.0 cw)) (b2 b0)
         (a0 (+ 1.0 al)) (a1 (* -2.0 cw)) (a2 (- 1.0 al)))
    (list (list (/ b0 a0) (/ b1 a0) (/ b2 a0))
          (list 1.0 (/ a1 a0) (/ a2 a0)))))

(define (audio-biquad-highpass fc sr . rest)
  "RBJ 2nd-order highpass biquad coefficients (list b a). Optional [Q=0.7071]."
  (let* ((Q  (if (null? rest) 0.70710678 (car rest)))
         (w0 (* %audio-2pi (/ (exact->inexact fc) sr)))
         (cw (cos w0)) (sw (sin w0)) (al (/ sw (* 2.0 Q)))
         (b0 (/ (+ 1.0 cw) 2.0)) (b1 (- (+ 1.0 cw))) (b2 b0)
         (a0 (+ 1.0 al)) (a1 (* -2.0 cw)) (a2 (- 1.0 al)))
    (list (list (/ b0 a0) (/ b1 a0) (/ b2 a0))
          (list 1.0 (/ a1 a0) (/ a2 a0)))))

(define (audio-biquad-bandpass fc sr . rest)
  "RBJ 2nd-order constant-peak-gain bandpass biquad (list b a). Optional [Q=1.0]."
  (let* ((Q  (if (null? rest) 1.0 (car rest)))
         (w0 (* %audio-2pi (/ (exact->inexact fc) sr)))
         (cw (cos w0)) (sw (sin w0)) (al (/ sw (* 2.0 Q)))
         (a0 (+ 1.0 al)) (a1 (* -2.0 cw)) (a2 (- 1.0 al)))
    (list (list (/ al a0) 0.0 (/ (- al) a0))
          (list 1.0 (/ a1 a0) (/ a2 a0)))))

(define (audio-biquad-notch fc sr . rest)
  "RBJ 2nd-order notch (band-stop) biquad (list b a). Optional [Q=4.0]."
  (let* ((Q  (if (null? rest) 4.0 (car rest)))
         (w0 (* %audio-2pi (/ (exact->inexact fc) sr)))
         (cw (cos w0)) (sw (sin w0)) (al (/ sw (* 2.0 Q)))
         (a0 (+ 1.0 al)) (a1 (* -2.0 cw)) (a2 (- 1.0 al)))
    (list (list (/ 1.0 a0) (/ (* -2.0 cw) a0) (/ 1.0 a0))
          (list 1.0 (/ a1 a0) (/ a2 a0)))))

(define (audio-biquad-peaking fc sr gain-db . rest)
  "RBJ peaking EQ biquad (list b a) boosting/cutting `gain-db` at `fc` Hz. Optional [Q=1.0]."
  (let* ((Q  (if (null? rest) 1.0 (car rest)))
         (A  (** 10.0 (/ gain-db 40.0)))
         (w0 (* %audio-2pi (/ (exact->inexact fc) sr)))
         (cw (cos w0)) (sw (sin w0)) (al (/ sw (* 2.0 Q)))
         (b0 (+ 1.0 (* al A))) (b1 (* -2.0 cw)) (b2 (- 1.0 (* al A)))
         (a0 (+ 1.0 (/ al A))) (a1 (* -2.0 cw)) (a2 (- 1.0 (/ al A))))
    (list (list (/ b0 a0) (/ b1 a0) (/ b2 a0))
          (list 1.0 (/ a1 a0) (/ a2 a0)))))

(define (audio-biquad-lowshelf fc sr gain-db . rest)
  "RBJ low-shelf EQ biquad (list b a). Optional [Q=0.7071]."
  (let* ((Q  (if (null? rest) 0.70710678 (car rest)))
         (A  (** 10.0 (/ gain-db 40.0)))
         (w0 (* %audio-2pi (/ (exact->inexact fc) sr)))
         (cw (cos w0)) (sw (sin w0))
         (al (/ sw (* 2.0 Q)))
         (sA (* 2.0 (sqrt A) al))
         (b0 (* A (+ (+ A 1.0) (* (- (- A 1.0)) cw) sA)))
         (b1 (* 2.0 A (+ (- A 1.0) (* (- (+ A 1.0)) cw))))
         (b2 (* A (+ (+ A 1.0) (* (- (- A 1.0)) cw) (- sA))))
         (a0 (+ (+ A 1.0) (* (- A 1.0) cw) sA))
         (a1 (* -2.0 (+ (- A 1.0) (* (+ A 1.0) cw))))
         (a2 (+ (+ A 1.0) (* (- A 1.0) cw) (- sA))))
    (list (list (/ b0 a0) (/ b1 a0) (/ b2 a0))
          (list 1.0 (/ a1 a0) (/ a2 a0)))))

(define (audio-biquad-highshelf fc sr gain-db . rest)
  "RBJ high-shelf EQ biquad (list b a). Optional [Q=0.7071]."
  (let* ((Q  (if (null? rest) 0.70710678 (car rest)))
         (A  (** 10.0 (/ gain-db 40.0)))
         (w0 (* %audio-2pi (/ (exact->inexact fc) sr)))
         (cw (cos w0)) (sw (sin w0))
         (al (/ sw (* 2.0 Q)))
         (sA (* 2.0 (sqrt A) al))
         (b0 (* A (+ (+ A 1.0) (* (- A 1.0) cw) sA)))
         (b1 (* -2.0 A (+ (- A 1.0) (* (+ A 1.0) cw))))
         (b2 (* A (+ (+ A 1.0) (* (- A 1.0) cw) (- sA))))
         (a0 (+ (+ A 1.0) (* (- (- A 1.0)) cw) sA))
         (a1 (* 2.0 (+ (- A 1.0) (* (- (+ A 1.0)) cw))))
         (a2 (+ (+ A 1.0) (* (- (- A 1.0)) cw) (- sA))))
    (list (list (/ b0 a0) (/ b1 a0) (/ b2 a0))
          (list 1.0 (/ a1 a0) (/ a2 a0)))))

(define (audio-biquad-allpass fc sr . rest)
  "RBJ 2nd-order allpass biquad (list b a). Optional [Q=0.7071]."
  (let* ((Q  (if (null? rest) 0.70710678 (car rest)))
         (w0 (* %audio-2pi (/ (exact->inexact fc) sr)))
         (cw (cos w0)) (sw (sin w0)) (al (/ sw (* 2.0 Q)))
         (a0 (+ 1.0 al)))
    (list (list (/ (- 1.0 al) a0) (/ (* -2.0 cw) a0) 1.0)
          (list 1.0 (/ (* -2.0 cw) a0) (/ (- 1.0 al) a0)))))

;; High-level biquad filter convenience wrappers
(define (audio-lowpass x sr fc . rest)
  "Apply RBJ lowpass filter at `fc` Hz (optional [Q=0.7071] [zero-phase?=#f])."
  (let* ((Q  (if (>= (length rest) 1) (car rest) 0.70710678))
         (zp (if (>= (length rest) 2) (cadr rest) #f))
         (ba (audio-biquad-lowpass fc sr Q)))
    (if zp (audio-filtfilt (car ba) (cadr ba) x) (audio-lfilter (car ba) (cadr ba) x))))

(define (audio-highpass x sr fc . rest)
  "Apply RBJ highpass filter at `fc` Hz (optional [Q=0.7071] [zero-phase?=#f])."
  (let* ((Q  (if (>= (length rest) 1) (car rest) 0.70710678))
         (zp (if (>= (length rest) 2) (cadr rest) #f))
         (ba (audio-biquad-highpass fc sr Q)))
    (if zp (audio-filtfilt (car ba) (cadr ba) x) (audio-lfilter (car ba) (cadr ba) x))))

(define (audio-bandpass x sr fc . rest)
  "Apply RBJ bandpass filter centered at `fc` Hz (optional [Q=1.0] [zero-phase?=#f])."
  (let* ((Q  (if (>= (length rest) 1) (car rest) 1.0))
         (zp (if (>= (length rest) 2) (cadr rest) #f))
         (ba (audio-biquad-bandpass fc sr Q)))
    (if zp (audio-filtfilt (car ba) (cadr ba) x) (audio-lfilter (car ba) (cadr ba) x))))

(define (audio-notch x sr fc . rest)
  "Apply RBJ notch filter at `fc` Hz (optional [Q=4.0] [zero-phase?=#f])."
  (let* ((Q  (if (>= (length rest) 1) (car rest) 4.0))
         (zp (if (>= (length rest) 2) (cadr rest) #f))
         (ba (audio-biquad-notch fc sr Q)))
    (if zp (audio-filtfilt (car ba) (cadr ba) x) (audio-lfilter (car ba) (cadr ba) x))))

(define (audio-peaking-eq x sr fc gain-db . rest)
  "Apply RBJ peaking EQ at `fc` Hz by `gain-db` dB (optional [Q=1.0])."
  (let* ((Q  (if (null? rest) 1.0 (car rest)))
         (ba (audio-biquad-peaking fc sr gain-db Q)))
    (audio-lfilter (car ba) (cadr ba) x)))

(define (audio-freqz b a sr . rest)
  "Compute frequency response of filter (b, a) via FFT. Returns (list freqs-hz complex-H mag)."
  (let* ((nfft (if (null? rest) 1024 (car rest)))
         (bt   (if (tensor? b) (b 'to 'float32) (tensor b 'dtype 'float32)))
         (at   (if (tensor? a) (a 'to 'float32) (tensor a 'dtype 'float32)))
         (bp   (nn-pad bt (list 0 (max 0 (- nfft (bt 'numel)))) 'constant 0.0))
         (ap   (nn-pad at (list 0 (max 0 (- nfft (at 'numel)))) 'constant 0.0))
         (H    (/ (fft-rfft (bp [:nfft])) (+ (fft-rfft (ap [:nfft])) 1e-12)))
         (nf   (H 'numel))
         (freqs (tensor-linspace 0.0 (/ sr 2.0) nf 'dtype 'float32)))
    (list freqs H (abs H))))

;; ==================== 6. STFT, Mel Spectrogram & MFCC ====================

(define (audio-stft x . rest)
  "Short-Time Fourier Transform via `tensor-unfold` + `fft-rfft`.
(audio-stft x [n-fft=1024] [hop=256] [win-kind='hann] [center?=#t]) -> complex [n-fft/2+1, T]."
  (let* ((nfft   (if (>= (length rest) 1) (car rest) 1024))
         (hop    (if (>= (length rest) 2) (cadr rest) (// nfft 4)))
         (wkind  (if (>= (length rest) 3) (caddr rest) 'hann))
         (center (if (>= (length rest) 4) (cadddr rest) #t))
         (frames (audio-frame x nfft hop center))
         (win    (audio-window nfft wkind (frames 'device)))
         (spec   (fft-rfft (* frames win) 1)))   ; [T, F]
    ((spec 'transpose 0 1) 'contiguous)))        ; [F, T]

(define (audio-istft spec . rest)
  "Inverse STFT reconstructing a 1D waveform from complex [F, T] spectrogram.
(audio-istft spec [hop=256] [win-kind='hann] [length=#f] [center?=#t])."
  (let* ((nf     (car (spec 'shape)))
         (nfft   (* 2 (- nf 1)))
         (hop    (if (>= (length rest) 1) (car rest) (// nfft 4)))
         (wkind  (if (>= (length rest) 2) (cadr rest) 'hann))
         (reqlen (if (>= (length rest) 3) (caddr rest) #f))
         (center (if (>= (length rest) 4) (cadddr rest) #t))
         (frames (fft-irfft (spec 'transpose 0 1) nfft 1))  ; [T, nfft]
         (win    (audio-window nfft wkind (frames 'device)))
         (pad    (if center (// nfft 2) 0))
         (raw    (audio-overlap-add frames win hop 0))
         (trimmed (if (and center (> (raw 'numel) (* 2 pad)))
                      (raw [pad:(- (raw 'numel) pad)])
                      raw)))
    (if (and reqlen (integer? reqlen))
        (if (>= (trimmed 'numel) reqlen)
            (trimmed [:reqlen])
            (nn-pad trimmed (list 0 (- reqlen (trimmed 'numel))) 'constant 0.0))
        trimmed)))

(define (audio-spectrogram x . rest)
  "Compute magnitude (or 'power / 'db) STFT spectrogram [F, T]."
  (let* ((nfft  (if (>= (length rest) 1) (car rest) 1024))
         (hop   (if (>= (length rest) 2) (cadr rest) (// nfft 4)))
         (mode  (if (>= (length rest) 3) (caddr rest) 'mag))
         (mag   (abs (audio-stft x nfft hop))))
    (cond
      ((eq? mode 'power) (** mag 2))
      ((eq? mode 'db)    (audio-db mag))
      (else mag))))

(define (audio-hz->mel hz)
  "Convert frequency in Hz (scalar or tensor) to Mel scale."
  (* 2595.0 (/ (log (+ 1.0 (/ hz 700.0))) (log 10.0))))

(define (audio-mel->hz mel)
  "Convert Mel scale (scalar or tensor) to Hz."
  (* 700.0 (- (** 10.0 (/ mel 2595.0)) 1.0)))

(define (audio-mel-filterbank sr nfft n-mels . rest)
  "Build Slaney-normalized triangular Mel filterbank matrix [n-mels, nfft/2+1]."
  (let* ((fmin  (if (>= (length rest) 1) (car rest) 0.0))
         (fmax  (if (>= (length rest) 2) (cadr rest) (/ sr 2.0)))
         (nf    (+ (// nfft 2) 1))
         (mpts  (tensor-linspace (audio-hz->mel fmin) (audio-hz->mel fmax) (+ n-mels 2) 'dtype 'float32))
         (hzpts (audio-mel->hz mpts))
         (freqs (tensor-linspace 0.0 (/ sr 2.0) nf 'dtype 'float32))
         (f-lo  ((hzpts [:-2])  'reshape (list n-mels 1)))
         (f-mid ((hzpts [1:-1]) 'reshape (list n-mels 1)))
         (f-hi  ((hzpts [2:])   'reshape (list n-mels 1)))
         (ff    (freqs 'reshape (list 1 nf)))
         (up    (/ (- ff f-lo)  (+ (- f-mid f-lo) 1e-8)))
         (dn    (/ (- f-hi ff)  (+ (- f-hi f-mid) 1e-8)))
         (fb    (max (min up dn) 0.0))
         (enorm (/ 2.0 (+ (- f-hi f-lo) 1e-8))))
    (* fb enorm)))

(define (audio-mel-spectrogram x sr . rest)
  "Compute Mel power spectrogram [n-mels, T]."
  (let* ((nfft   (if (>= (length rest) 1) (car rest) 1024))
         (hop    (if (>= (length rest) 2) (cadr rest) 256))
         (n-mels (if (>= (length rest) 3) (caddr rest) 64))
         (fmin   (if (>= (length rest) 4) (cadddr rest) 0.0))
         (pwr    (** (abs (audio-stft x nfft hop)) 2))
         (fb     ((audio-mel-filterbank sr nfft n-mels fmin (/ sr 2.0)) 'to (pwr 'device))))
    (@ fb pwr)))

(define (audio-mfcc x sr . rest)
  "Compute Mel-Frequency Cepstral Coefficients [n-mfcc, T] via DCT-II of log-Mel spectrogram."
  (let* ((n-mfcc (if (>= (length rest) 1) (car rest) 13))
         (nfft   (if (>= (length rest) 2) (cadr rest) 1024))
         (hop    (if (>= (length rest) 3) (caddr rest) 256))
         (n-mels (if (>= (length rest) 4) (cadddr rest) 64))
         (logmel (log (+ (audio-mel-spectrogram x sr nfft hop n-mels) 1e-8)))
         (k      ((tensor-arange n-mfcc 'dtype 'float32) 'reshape (list n-mfcc 1)))
         (n      ((+ (tensor-arange n-mels 'dtype 'float32) 0.5) 'reshape (list 1 n-mels)))
         (dct    (* (sqrt (/ 2.0 n-mels)) (cos (* (/ %audio-pi n-mels) k n))))
         (dct    (dct 'to (logmel 'device))))
    (@ dct logmel)))

;; ==================== 7. Constant-Q Transform in the Time Domain ====================

(define (audio-cqt-freqs fmin n-bins . rest)
  "Return [n-bins] float32 tensor of Constant-Q center frequencies f_k = fmin * 2^(k / B)."
  (let* ((bpo (if (null? rest) 12 (car rest)))
         (k   (tensor-arange n-bins 'dtype 'float32)))
    (* fmin (** 2.0 (/ k (exact->inexact bpo))))))

(define (audio-cqt-kernels sr fmin n-bins . rest)
  "Build time-domain Constant-Q complex Morlet/Hann FIR filterbank kernels.
(audio-cqt-kernels sr fmin n-bins [bins-per-octave=12] [q-scale=1.0] [device='cpu])
Returns (list W-cos W-sin freqs lengths), where W-cos and W-sin have shape [n-bins, 1, max-len]."
  (let* ((bpo    (if (>= (length rest) 1) (car rest) 12))
         (qscale (if (>= (length rest) 2) (cadr rest) 1.0))
         (dev    (if (>= (length rest) 3) (caddr rest) 'cpu))
         (Q      (* qscale (/ 1.0 (- (** 2.0 (/ 1.0 bpo)) 1.0))))
         (freqs  (audio-cqt-freqs fmin n-bins bpo))
         (f0     ((freqs [0]) 'item))
         (max-n0 (max 3 (inexact->exact (ceiling (/ (* Q sr) f0)))))
         (max-n  (if (even? max-n0) (+ max-n0 1) max-n0))
         (w-cos  (tensor-zeros (list n-bins 1 max-n) 'dtype 'float32))
         (w-sin  (tensor-zeros (list n-bins 1 max-n) 'dtype 'float32))
         (lens   (tensor-zeros (list n-bins) 'dtype 'int64)))
    (for* (k 0 n-bins)
      (let* ((fk   ((freqs [k]) 'item))
             (nk0  (max 3 (min max-n (inexact->exact (ceiling (/ (* Q sr) fk))))))
             (nk   (if (even? nk0) (+ nk0 1) nk0))
             (off  (// (- max-n nk) 2))
             (win  (audio-window nk 'hann))
             (wn   (/ win (+ (tensor-sum win) 1e-8)))
             ;; Centered time axis t in [-T/2, +T/2] for zero-phase kernels
             (half (/ (- nk 1.0) 2.0))
             (tn   (/ (- (tensor-arange nk 'dtype 'float32) half) (exact->inexact sr)))
             (ang  (* %audio-2pi fk tn))
             (kc   (* wn (cos ang)))
             (ks   (* (- wn) (sin ang))))
        (w-cos [k, 0, off:(+ off nk)] kc)
        (w-sin [k, 0, off:(+ off nk)] ks)
        (lens  [k] nk)))
    (list (w-cos 'to dev) (w-sin 'to dev) (freqs 'to dev) (lens 'to dev))))

(define (audio-cqt-time x sr . rest)
  "Time-Domain Constant-Q Transform via vectorized PyTorch `nn-conv1d` filterbank!
(audio-cqt-time x sr [fmin=65.41] [n-bins=60] [bins-per-octave=12] [hop=256] [q-scale=1.0])
Returns complex tensor of shape [n-bins, T] (differentiable and runs on CPU or XPU)."
  (let* ((fmin   (if (>= (length rest) 1) (car rest) 65.40639))  ; C2
         (n-bins (if (>= (length rest) 2) (cadr rest) 60))       ; 5 octaves
         (bpo    (if (>= (length rest) 3) (caddr rest) 12))
         (hop    (if (>= (length rest) 4) (cadddr rest) 256))
         (qscale (if (>= (length rest) 5) (list-ref rest 4) 1.0))
         (x1     (audio-to-mono (x 'to 'float32)))
         (dev    (x1 'device))
         (kb     (audio-cqt-kernels sr fmin n-bins bpo qscale dev))
         (w-cos  (car kb))
         (w-sin  (cadr kb))
         (max-n  (caddr (w-cos 'shape)))
         (pad    (// (- max-n 1) 2))
         (xp     (nn-pad (x1 'reshape (list 1 1 (x1 'numel))) (list pad pad) 'reflect))
         (re     ((nn-conv1d xp w-cos #f hop 0) 'squeeze 0))
         (im     ((nn-conv1d xp w-sin #f hop 0) 'squeeze 0)))
    (tensor-complex re im)))

(define audio-cqt audio-cqt-time)

(define (audio-cqt-magnitude x sr . rest)
  "Magnitude (or dB if trailing 'db) of Time-Domain Constant-Q Transform [n-bins, T]."
  (let* ((want-db (and (member 'db rest) #t))
         (args    (filter (lambda (a) (not (eq? a 'db))) rest))
         (mag     (abs (apply audio-cqt-time x sr args))))
    (if want-db (audio-db mag) mag)))

(define (audio-icqt-time cqt-spec sr . rest)
  "Approximate Time-Domain Inverse Constant-Q synthesis via transposed conjugate filterbank."
  (let* ((n-bins (car (cqt-spec 'shape)))
         (nf     (cadr (cqt-spec 'shape)))
         (fmin   (if (>= (length rest) 1) (car rest) 65.40639))
         (bpo    (if (>= (length rest) 2) (cadr rest) 12))
         (hop    (if (>= (length rest) 3) (caddr rest) 256))
         (qscale (if (>= (length rest) 4) (cadddr rest) 1.0))
         (dev    (cqt-spec 'device))
         (kb     (audio-cqt-kernels sr fmin n-bins bpo qscale dev))
         (w-cos  ((car kb) 'squeeze 1))     ; [K, max-n]
         (w-sin  ((cadr kb) 'squeeze 1))    ; [K, max-n]
         (freqs  (caddr kb))
         (max-n  (cadr (w-cos 'shape)))
         ;; Bandwidth weighting proportional to f_k (or kernel norm^2) for balanced reconstruction
         (knorm  (+ (tensor-sum (+ (** w-cos 2) (** w-sin 2)) 1 #t) 1e-8))
         (re     (tensor-real cqt-spec))    ; [K, T]
         (im     (tensor-imag cqt-spec))    ; [K, T]
         ;; Synthesize each frame t: sum_k 2 * (re[k,t]*w_cos[k] - im[k,t]*w_sin[k]) / knorm[k]
         (frames (* 2.0 (- (@ (re 'transpose 0 1) (/ w-cos knorm))
                           (@ (im 'transpose 0 1) (/ w-sin knorm)))))
         (win    (audio-window max-n 'rect dev))
         (raw    (audio-overlap-add frames win hop 0))
         (pad    (// (- max-n 1) 2))
         (out-n  (* nf hop)))
    (if (> (raw 'numel) (+ pad out-n))
        (raw [pad:(+ pad out-n)])
        raw)))

;; ==================== 8. Cepstrum & Homomorphic Processing ====================

(define (audio-unwrap-phase phase . rest)
  "Unwrap phase tensor (radians) along `dim` (default -1) removing +/- 2*pi discontinuities."
  (let* ((dim (if (null? rest) -1 (car rest)))
         (n   (list-ref (phase 'shape) (if (< dim 0) (+ (phase 'ndim) dim) dim))))
    (if (<= n 1)
        phase
        (let* ((d  (- (tensor-narrow phase dim 1 (- n 1))
                      (tensor-narrow phase dim 0 (- n 1))))
               ;; Wrap differences into (-pi, pi]
               (dw (- (% (+ d %audio-pi) %audio-2pi) %audio-pi))
               (corr (- dw d))
               (zeros (tensor-zeros-like (tensor-narrow phase dim 0 1)))
               (cum (tensor-cumsum (tensor-cat (list zeros corr) dim) dim)))
          (+ phase cum)))))

(define (audio-real-cepstrum x . rest)
  "Real cepstrum: Re(IFFT(log(|FFT(x)| + eps))). Optional [nfft]."
  (let* ((x1   (audio-to-mono (x 'to 'float32)))
         (nfft (if (null? rest) (x1 'numel) (car rest)))
         (xp   (if (> nfft (x1 'numel))
                   (nn-pad x1 (list 0 (- nfft (x1 'numel))) 'constant 0.0)
                   (x1 [:nfft])))
         (logm (log (+ (abs (fft-fft xp)) 1e-10))))
    (tensor-real (fft-ifft logm))))

(define (audio-power-cepstrum x . rest)
  "Power cepstrum: |IFFT(log(|FFT(x)|^2 + eps))|^2."
  (let* ((x1   (audio-to-mono (x 'to 'float32)))
         (nfft (if (null? rest) (x1 'numel) (car rest)))
         (xp   (if (> nfft (x1 'numel))
                   (nn-pad x1 (list 0 (- nfft (x1 'numel))) 'constant 0.0)
                   (x1 [:nfft])))
         (logp (log (+ (** (abs (fft-fft xp)) 2) 1e-12))))
    (** (abs (fft-ifft logp)) 2)))

(define (audio-complex-cepstrum x . rest)
  "Complex cepstrum using unwrapped phase: Re(IFFT(log|X| + j*unwrap(angle(X))))."
  (let* ((x1   (audio-to-mono (x 'to 'float32)))
         (nfft (if (null? rest) (x1 'numel) (car rest)))
         (xp   (if (> nfft (x1 'numel))
                   (nn-pad x1 (list 0 (- nfft (x1 'numel))) 'constant 0.0)
                   (x1 [:nfft])))
         (X    (fft-fft xp))
         (logm (log (+ (abs X) 1e-10)))
         (ph   (audio-unwrap-phase (tensor-angle X) 0)))
    (tensor-real (fft-ifft (tensor-complex logm ph)))))

(define (audio-cepstral-lifter ceps cutoff . rest)
  "Apply low-time ('low, default) or high-time ('high) liftering to real cepstrum at quefrency `cutoff`."
  (let* ((mode (if (null? rest) 'low (car rest)))
         (n    (ceps 'numel))
         (idx  (tensor-arange n 'dtype 'int64 'device (ceps 'device)))
         (q    (min idx (- n idx)))
         (mask (if (eq? mode 'high)
                   ((> q cutoff) 'to 'float32)
                   ((<= q cutoff) 'to 'float32))))
    (* ceps mask)))

(define (audio-cepstral-envelope x cutoff . rest)
  "Extract smooth spectral envelope (linear magnitude, [nfft/2+1]) via low-time cepstral liftering."
  (let* ((nfft (if (null? rest) (x 'numel) (car rest)))
         (ceps (audio-real-cepstrum x nfft))
         (lift (audio-cepstral-lifter ceps cutoff 'low))
         (env  (exp (tensor-real (fft-rfft lift)))))
    env))

(define (audio-cepstral-pitch x sr . rest)
  "Estimate fundamental frequency F0 (Hz) from real cepstrum peak in [fmin=60, fmax=500] Hz."
  (let* ((fmin (if (>= (length rest) 1) (car rest) 60.0))
         (fmax (if (>= (length rest) 2) (cadr rest) 500.0))
         (x1   (audio-to-mono (x 'to 'float32)))
         (win  (* x1 (audio-window (x1 'numel) 'hann (x1 'device))))
         (ceps (audio-real-cepstrum win))
         (qmin (max 2 (inexact->exact (floor (/ sr fmax)))))
         (qmax (min (// (ceps 'numel) 2) (inexact->exact (ceiling (/ sr fmin)))))
         (sub  (ceps [qmin:qmax]))
         (pk   (+ qmin ((tensor-argmax sub) 'item))))
    (/ (exact->inexact sr) pk)))

;; ==================== 9. Linear Predictive Coding (LPC) ====================

(define (audio-autocorr x . rest)
  "Fast FFT-based autocorrelation r[0..max-lag] via Wiener-Khinchin theorem."
  (let* ((x1     (audio-to-mono (x 'to 'float32)))
         (n      (x1 'numel))
         (maxlag (if (null? rest) (- n 1) (min (- n 1) (car rest))))
         ;; Next power of 2 >= 2*n for linear (non-circular) autocorrelation
         (nfft   (let loop ((p 1)) (if (>= p (* 2 n)) p (loop (* p 2)))))
         (xp     (nn-pad x1 (list 0 (- nfft n)) 'constant 0.0))
         (X      (fft-rfft xp))
         (r      (fft-irfft (** (abs X) 2) nfft)))
    (r [:(+ maxlag 1)])))

(define (audio-lpc x order)
  "Compute Linear Predictive Coding model of order `order` via Levinson-Durbin recursion.
Returns (list a-coeffs gain reflection-coeffs) where A(z) = 1 + a1 z^-1 + ... + ap z^-p."
  (let* ((x1   (audio-to-mono (x 'to 'float32)))
         (r    (audio-autocorr x1 order))
         (pack (%audio-levinson-native r order))
         (a    ((pack [:(+ order 1)]) 'to 'float32))
         (gain ((pack [(+ order 1)]) 'item))
         (kref ((pack [(+ order 2):]) 'to 'float32)))
    (list a gain kref)))

(define (audio-lpc-residual x a-coeffs)
  "Inverse-filter signal `x` through LPC analysis filter A(z) to obtain the excitation residual."
  (audio-lfilter a-coeffs '(1.0) x))

(define (audio-lpc-synthesize excitation a-coeffs . rest)
  "Synthesize signal from excitation residual through LPC all-pole filter G / A(z) (default G=1.0)."
  (let ((gain (if (null? rest) 1.0 (car rest))))
    (audio-lfilter (list gain) a-coeffs excitation)))

(define (audio-lpc-spectrum a-coeffs gain sr . rest)
  "Compute smooth LPC all-pole magnitude spectrum |G / A(e^jw)|. Returns (list freqs-hz mag)."
  (let* ((nfft (if (null? rest) 1024 (car rest)))
         (fz   (audio-freqz (list gain) a-coeffs sr nfft)))
    (list (car fz) (caddr fz))))

(define (audio-lpc-formants a-coeffs sr . rest)
  "Estimate vocal-tract formant frequencies (Hz) from local spectral peaks of 1 / |A(e^jw)|."
  (let* ((n-formants (if (>= (length rest) 1) (car rest) 4))
         (nfft       (if (>= (length rest) 2) (cadr rest) 2048))
         (spec       (audio-lpc-spectrum a-coeffs 1.0 sr nfft))
         (freqs      (car spec))
         (mag        (cadr spec))
         (nf         (mag 'numel))
         ;; Local maxima strictly inside (1 .. nf-2) above 90 Hz
         (l-ok       (> (mag [1:-1]) (mag [:-2])))
         (r-ok       (> (mag [1:-1]) (mag [2:])))
         (f-ok       (> (freqs [1:-1]) 90.0))
         (peaks      (tensor-nonzero (& l-ok r-ok f-ok))))
    (if (= (peaks 'numel) 0)
        '()
        (let* ((idxs  ((peaks 'flatten) '->list))
               (fvals (map (lambda (i) ((freqs [(+ i 1)]) 'item)) idxs)))
          ;; Return lowest `n-formants` formant peaks in Hz
          (let loop ((xs fvals) (k 0) (acc '()))
            (if (or (null? xs) (>= k n-formants))
                (reverse acc)
                (loop (cdr xs) (+ k 1) (cons (car xs) acc))))))))

;; ==================== 10. Pitch Detection (YIN), TD-PSOLA & Pitch Shifting ====================

(define (audio-yin-pitch frame sr . rest)
  "YIN fundamental frequency estimator (de Cheveigne & Kawahara 2002).
(audio-yin-pitch frame sr [fmin=60] [fmax=600] [threshold=0.15])
Returns (list f0-hz aperiodicity-score) — f0-hz is 0.0 when unvoiced."
  (let* ((fmin  (if (>= (length rest) 1) (car rest) 60.0))
         (fmax  (if (>= (length rest) 2) (cadr rest) 600.0))
         (th    (if (>= (length rest) 3) (caddr rest) 0.15))
         (x     (audio-to-mono (frame 'to 'float32)))
         (n     (x 'numel))
         (half  (// n 2))
         (t-min (max 2 (inexact->exact (floor (/ sr fmax)))))
         (t-max (min (- half 1) (inexact->exact (ceiling (/ sr fmin))))))
    (if (<= t-max (+ t-min 2))
        (list 0.0 1.0)
        (let* ((w     (- n half))
               ;; Difference function d(tau) = sum_{j=0}^{w-1} (x[j] - x[j+tau])^2
               ;; computed in O(N log N) via FFT cross-correlation + cumsum energies!
               (x2    (** x 2))
               (cs    (tensor-cat (list (tensor '(0.0) 'dtype 'float32 'device (x 'device))
                                        (tensor-cumsum x2 0)) 0))
               (e0    ((cs [w]) 'item))
               (etau  (- (cs [w:(+ w half)]) (cs [:half])))
               (nfft  (let loop ((p 1)) (if (>= p (* 2 n)) p (loop (* p 2)))))
               (x-a   (nn-pad (x [:w]) (list 0 (- nfft w)) 'constant 0.0))
               (x-b   (nn-pad x (list 0 (- nfft n)) 'constant 0.0))
               (r     (fft-irfft (* (tensor-conj (fft-rfft x-a)) (fft-rfft x-b)) nfft))
               (d     (max (- (+ e0 etau) (* 2.0 (r [:half]))) 0.0))
               ;; Cumulative mean normalized difference function (CMNDF)
               (d1    (d [1:]))
               (taus  (tensor-arange 1 half 'dtype 'float32 'device (x 'device)))
               (cmnd1 (/ (* d1 taus) (+ (tensor-cumsum d1 0) 1e-12)))
               (cmnd  (tensor-cat (list (tensor '(1.0) 'dtype 'float32 'device (x 'device)) cmnd1) 0))
               (sub   (cmnd [t-min:t-max]))
               ;; First local minimum below threshold, else global minimum in [t-min, t-max)
               (below (tensor-nonzero (< sub th)))
               (tau0
                (if (> (below 'numel) 0)
                    (let ((i0 (+ t-min ((below [0, 0]) 'item))))
                      ;; Walk forward while CMND keeps decreasing to reach local valley
                      (let walk ((k i0))
                        (if (and (< (+ k 1) t-max)
                                 (< ((cmnd [(+ k 1)]) 'item) ((cmnd [k]) 'item)))
                            (walk (+ k 1))
                            k)))
                    (+ t-min ((tensor-argmin sub) 'item))))
               (val   ((cmnd [tau0]) 'item))
               ;; Parabolic interpolation around tau0 for sub-sample precision
               (tau-ref
                (if (and (> tau0 1) (< (+ tau0 1) half))
                    (let* ((y0 ((cmnd [(- tau0 1)]) 'item))
                           (y1 ((cmnd [tau0]) 'item))
                           (y2 ((cmnd [(+ tau0 1)]) 'item))
                           (den (+ (- y0 (* 2.0 y1)) y2)))
                      (if (> (abs den) 1e-12)
                          (+ tau0 (* 0.5 (/ (- y0 y2) den)))
                          (exact->inexact tau0)))
                    (exact->inexact tau0))))
          (if (< val 0.5)
              (list (/ (exact->inexact sr) tau-ref) val)
              (list 0.0 val))))))

(define (audio-pitch-track x sr . rest)
  "Track frame-by-frame fundamental frequency F0 contour (Hz) across a 1D waveform using YIN.
(audio-pitch-track x sr [win-len=1024] [hop=256] [fmin=60] [fmax=600]) -> 1D float32 tensor [T]."
  (let* ((wlen   (if (>= (length rest) 1) (car rest) 1024))
         (hop    (if (>= (length rest) 2) (cadr rest) 256))
         (fmin   (if (>= (length rest) 3) (caddr rest) 60.0))
         (fmax   (if (>= (length rest) 4) (cadddr rest) 600.0))
         (frames (audio-frame x wlen hop #t))
         (nf     (car (frames 'shape)))
         (out    (tensor-zeros (list nf) 'dtype 'float32)))
    (for* (i 0 nf)
      (let ((res (audio-yin-pitch (frames [i, :]) sr fmin fmax)))
        (out [i] (car res))))
    out))

(define (audio-pitch-marks x sr . rest)
  "Find pitch-synchronous epoch / glottal closure marks (sample indices) for TD-PSOLA.
(audio-pitch-marks x sr [fmin=60] [fmax=600] [f0-hint=#f]) -> 1D float64 tensor of mark positions."
  (let* ((fmin    (if (>= (length rest) 1) (car rest) 60.0))
         (fmax    (if (>= (length rest) 2) (cadr rest) 600.0))
         (f0-hint (if (>= (length rest) 3) (caddr rest) #f))
         (x1      ((audio-to-mono (x 'to 'float32)) 'to 'cpu))
         (n       (x1 'numel))
         (wlen    (min n (max 512 (inexact->exact (ceiling (* 3.0 (/ sr fmin)))))))
         (hop     (max 128 (// wlen 4)))
         (f0-tr   (if f0-hint #f (audio-pitch-track x1 sr wlen hop fmin fmax)))
         (def-T   (/ (exact->inexact sr) (if f0-hint f0-hint 150.0))))
    (define (local-T pos)
      (if f0-hint
          (/ (exact->inexact sr) f0-hint)
          (let* ((fi (max 0 (min (- (f0-tr 'numel) 1) (inexact->exact (round (/ pos hop))))))
                 (f0 ((f0-tr [fi]) 'item)))
            (if (> f0 0.0) (/ (exact->inexact sr) f0) def-T))))
    ;; Start at global peak inside first pitch period
    (let* ((T0   (local-T 0.0))
           (s0   (min n (max 4 (inexact->exact (round T0)))))
           (m0   ((tensor-argmax (x1 [:s0])) 'item))
           (marks (list (exact->inexact m0))))
      (let loop ((cur (exact->inexact m0)))
        (let* ((T    (local-T cur))
               (pred (+ cur T)))
          (if (>= pred (- n 2))
              (tensor (reverse marks) 'dtype 'float64)
              ;; Search +/- 25% of T around predicted epoch for strongest waveform peak
              (let* ((rad (max 1 (inexact->exact (round (* 0.25 T)))))
                     (lo  (max (inexact->exact (floor (+ cur (* 0.5 T)))) (- (inexact->exact (round pred)) rad)))
                     (hi  (min n (+ (inexact->exact (round pred)) rad 1)))
                     (nxt (if (> hi lo)
                              (exact->inexact (+ lo ((tensor-argmax (x1 [lo:hi])) 'item)))
                              pred)))
                (set! marks (cons nxt marks))
                (loop nxt))))))))

(define (audio-psola x sr pitch-ratio . rest)
  "Time-Domain Pitch-Synchronous Overlap-Add (TD-PSOLA) pitch & time modification.
(audio-psola x sr pitch-ratio [time-ratio=1.0] [fmin=60] [fmax=600] [f0-hint=#f])
Preserves vocal-tract formants while independently shifting pitch (`pitch-ratio`) and duration (`time-ratio`)."
  (let* ((time-ratio (if (>= (length rest) 1) (car rest) 1.0))
         (fmin       (if (>= (length rest) 2) (cadr rest) 60.0))
         (fmax       (if (>= (length rest) 3) (caddr rest) 600.0))
         (f0-hint    (if (>= (length rest) 4) (cadddr rest) #f))
         (x1         (audio-to-mono (x 'to 'float32)))
         (marks      (audio-pitch-marks x1 sr fmin fmax f0-hint)))
    (%audio-psola-native x1 marks pitch-ratio time-ratio)))

(define (audio-phase-vocoder x rate . rest)
  "STFT Phase Vocoder time-stretching (`rate` > 1 speeds up / shortens; `rate` < 1 slows down / lengthens).
(audio-phase-vocoder x rate [n-fft=1024] [hop=256])."
  (let* ((nfft   (if (>= (length rest) 1) (car rest) 1024))
         (hop    (if (>= (length rest) 2) (cadr rest) (// nfft 4)))
         (spec   (audio-stft x nfft hop))      ; complex [F, T]
         (sh     (spec 'shape))
         (nf     (car sh)) (nt (cadr sh))
         (dev    (spec 'device))
         (mag    (abs spec))
         (ph     (tensor-angle spec))
         (omega  (* %audio-2pi hop (/ (tensor-arange nf 'dtype 'float32 'device dev) (exact->inexact nfft))))
         (n-out  (max 2 (+ 1 (inexact->exact (round (/ (- nt 1.0) rate))))))
         (tsteps (* (tensor-arange n-out 'dtype 'float32 'device dev) rate))
         (m-out  (tensor-zeros (list nf n-out) 'dtype 'float32 'device dev))
         (p-out  (tensor-zeros (list nf n-out) 'dtype 'float32 'device dev))
         (p-acc  (ph [:, 0]))
         (reqlen (max 1 (inexact->exact (round (/ (exact->inexact (x 'numel)) rate))))))
    (for* (k 0 n-out)
      (let* ((ts  ((tsteps [k]) 'item))
             (i0  (min (- nt 2) (inexact->exact (floor ts))))
             (i1  (+ i0 1))
             (a   (max 0.0 (min 1.0 (- ts i0))))
             ;; Linearly interpolate magnitude between adjacent analysis frames
             (mk  (+ (* (- 1.0 a) (mag [:, i0])) (* a (mag [:, i1]))))
             ;; Phase advance = expected bin phase + wrapped phase deviation
             (dp  (- (- (ph [:, i1]) (ph [:, i0])) omega))
             (dpw (- (% (+ dp %audio-pi) %audio-2pi) %audio-pi)))
        (m-out [:, k] mk)
        (p-out [:, k] p-acc)
        (set! p-acc (+ p-acc omega dpw))))
    (audio-istft (tensor-polar m-out p-out) hop 'hann reqlen #t)))

(define (audio-time-stretch x sr time-ratio . rest)
  "Stretch audio duration by `time-ratio` (>1 slower/longer, <1 faster/shorter) without changing pitch.
Optional [method='phase-vocoder ('psola)]."
  (let ((method (if (null? rest) 'phase-vocoder (car rest))))
    (if (eq? method 'psola)
        (audio-psola x sr 1.0 time-ratio)
        (audio-phase-vocoder x (/ 1.0 time-ratio)))))

(define (audio-pitch-shift x sr semitones . rest)
  "Shift audio pitch by `semitones` (e.g. +12 = +1 octave, -7 = -fifth) while preserving duration.
Optional [method='psola ('phase-vocoder / 'resample)]."
  (let* ((method (if (null? rest) 'psola (car rest)))
         (ratio  (** 2.0 (/ semitones 12.0)))
         (x1     (audio-to-mono (x 'to 'float32))))
    (cond
      ((eq? method 'psola)
       (audio-psola x1 sr ratio 1.0))
      ((eq? method 'phase-vocoder)
       ;; Stretch duration by `ratio`, then resample back to original length
       (let* ((stretched (audio-phase-vocoder x1 (/ 1.0 ratio)))
              (n         (x1 'numel))
              (m         (stretched 'numel))
              (s4        (stretched 'reshape (list 1 1 1 m)))
              (out4      (nn-interpolate s4 (list 1 n) 'bilinear #f)))
         (out4 'reshape (list n))))
      ((eq? method 'resample)
       (audio-resample x1 sr (inexact->exact (round (/ sr ratio)))))
      (else
       (error (format "audio-pitch-shift: unknown method ~s (expected 'psola, 'phase-vocoder, or 'resample)" method))))))

;; ==================== 11. Classic Audio Effects ====================

(define (audio-delay x sr delay-sec . rest)
  "Feedback delay / echo effect: (audio-delay x sr delay-sec [feedback=0.4] [mix=0.4])."
  (let* ((fb  (if (>= (length rest) 1) (car rest) 0.4))
         (mix (if (>= (length rest) 2) (cadr rest) 0.4))
         (x1  (audio-to-mono (x 'to 'float32)))
         (d   (max 1 (inexact->exact (round (* delay-sec sr)))))
         (wet (%audio-comb-native x1 d fb 0.1)))
    (+ (* (- 1.0 mix) x1) (* mix wet))))

(define (audio-reverb x sr . rest)
  "Schroeder algorithmic reverb (4 parallel damped comb filters -> 2 series allpass diffusers).
(audio-reverb x sr [room-size=0.75] [damping=0.3] [mix=0.35])."
  (let* ((room (if (>= (length rest) 1) (car rest) 0.75))
         (damp (if (>= (length rest) 2) (cadr rest) 0.3))
         (mix  (if (>= (length rest) 3) (caddr rest) 0.35))
         (x1   (audio-to-mono (x 'to 'float32)))
         (sc   (/ (exact->inexact sr) 44100.0))
         (c1   (%audio-comb-native x1 (inexact->exact (round (* 1557 sc))) room damp))
         (c2   (%audio-comb-native x1 (inexact->exact (round (* 1617 sc))) room damp))
         (c3   (%audio-comb-native x1 (inexact->exact (round (* 1491 sc))) room damp))
         (c4   (%audio-comb-native x1 (inexact->exact (round (* 1422 sc))) room damp))
         (sum  (* 0.25 (+ c1 c2 c3 c4)))
         (ap1  (%audio-allpass-native sum (inexact->exact (round (* 225 sc))) 0.5))
         (wet  (%audio-allpass-native ap1 (inexact->exact (round (* 556 sc))) 0.5)))
    (+ (* (- 1.0 mix) x1) (* mix wet))))

(define (audio-compressor x sr . rest)
  "Dynamic range compressor: (audio-compressor x sr [thresh-db=-18.0] [ratio=4.0] [attack-ms=10.0] [release-ms=100.0])."
  (let* ((th-db (if (>= (length rest) 1) (car rest) -18.0))
         (ratio (if (>= (length rest) 2) (cadr rest) 4.0))
         (rel   (if (>= (length rest) 4) (cadddr rest) 100.0))
         (x1    (audio-to-mono (x 'to 'float32)))
         ;; Smooth amplitude envelope via one-pole lowpass on |x|
         (alpha (exp (/ -1.0 (* (/ rel 1000.0) sr))))
         (env   (audio-lfilter (list (- 1.0 alpha)) (list 1.0 (- alpha)) (abs x1)))
         (env-db (audio-db env))
         (over  (max (- env-db th-db) 0.0))
         (gain-db (- (* over (- 1.0 (/ 1.0 ratio)))))
         (gain  (audio-from-db gain-db)))
    (* x1 gain)))
