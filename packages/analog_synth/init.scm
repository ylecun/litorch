;; lib/analog_synth.scm — Polyphonic Minimoog Model D / EMS VCS3 Analog Synthesizer Engine
;;
;; Combines classic Minimoog Model D architecture (3 anti-aliased PolyBLEP oscillators,
;; Osc 3 audio/LFO switch, CP3 mixer overdrive, 24 dB/oct nonlinear 4-pole transistor
;; ladder filter, dual exponential ADSR contours, glide) with signature EMS VCS3 ("Putney")
;; features (Ring Modulator, 5x5 Pin Modulation Matrix, Stereo Spring Reverb Tank).
;;
;; Audio DSP runs in a zero-allocation C++17 native kernel (`define-native`) operating
;; directly on contiguous float32 PyTorch tensors for sub-millisecond block latency at 48 kHz.
;;
;; Full bidirectional Linux ALSA / PipeWire Audio + MIDI integration via `lib/music.scm`.

(import "music")
(import "compiler")

;; ==================== Parameter & Matrix Index Tables ====================

(define %as-voice-stride 24)
(define %as-num-params   48)
(define %as-reverb-size  16384)

(define %as-param-map
  '((osc1-wave      . 0)
    (osc1-oct       . 1)
    (osc1-level     . 2)
    (osc1-pw        . 3)
    (osc2-wave      . 4)
    (osc2-oct       . 5)
    (osc2-semi      . 6)
    (osc2-detune    . 7)
    (osc2-level     . 8)
    (osc3-wave      . 9)
    (osc3-oct       . 10)
    (osc3-detune    . 11)
    (osc3-level     . 12)
    (osc3-kbd-track . 13)
    (osc3-lfo-hz    . 14)
    (ring-level     . 15)
    (noise-level    . 16)
    (noise-color    . 17)
    (drive          . 18)
    (cutoff         . 19)
    (resonance      . 20)
    (filter-env-amt . 21)
    (filter-kbd     . 22)
    (f-attack       . 23)
    (f-decay        . 24)
    (f-sustain      . 25)
    (f-release      . 26)
    (a-attack       . 27)
    (a-decay        . 28)
    (a-sustain      . 29)
    (a-release      . 30)
    (glide          . 31)
    (pitch-bend     . 32)
    (bend-range     . 33)
    (mod-wheel      . 34)
    (aftertouch     . 35)
    (stereo-spread  . 36)
    (reverb-mix     . 37)
    (reverb-decay   . 38)
    (master-gain    . 39)
    (vel-sens       . 40)))

(define %as-wave-names '#("Saw" "Shark" "Pulse" "Tri" "Sine"))

(define %as-matrix-sources '#("Osc3/LFO" "FiltEnv" "RingMod" "Noise" "MW+AT"))
(define %as-matrix-dests   '#("Osc1Pt" "Osc2Pt" "Cutoff" "PWM" "VCA"))

(define (analog-param-index name)
  "Return flat float32 index for an AnalogSynth parameter symbol."
  (let ((p (assq name %as-param-map)))
    (if p (cdr p) (error "AnalogSynth: unknown parameter" name))))

;; ==================== Native C++17 Per-Sample Analog DSP Kernel ====================

(define-native (%analog-render-block!
                (out tensor) (voices tensor) (params tensor)
                (matrix tensor) (reverb tensor)
                (nframes int64) (nvoices int64) (sr float32) -> void)
  "Render `nframes` stereo float32 samples into [2, nframes] tensor `out` using
8+ polyphonic Minimoog/VCS3 analog voices (PolyBLEP, Ring Mod, 5x5 Pin Matrix,
2x-oversampled 4-pole nonlinear Moog ladder filter, stereo spring reverb)."
  (let ((pout (tensor-data-f32 out))
        (pv   (tensor-data-f32 voices))
        (pp   (tensor-data-f32 params))
        (pm   (tensor-data-f32 matrix))
        (pr   (tensor-data-f32 reverb)))
    (c-inline "{
      constexpr float TWO_PI = 6.28318530717958647692f;
      constexpr float PI     = 3.14159265358979323846f;
      const int N = static_cast<int>(v_nframes);
      const int V = static_cast<int>(v_nvoices);
      const float sr = v_sr;
      const float inv_sr = 1.0f / sr;

      float* outL = v_pout;
      float* outR = v_pout + N;
      for (int i = 0; i < N; ++i) { outL[i] = 0.0f; outR[i] = 0.0f; }

      auto poly_blep = [](float t, float dt) -> float {
        if (dt <= 0.0f) return 0.0f;
        if (t < dt) {
          float x = t / dt;
          return x + x - x * x - 1.0f;
        } else if (t > 1.0f - dt) {
          float x = (t - 1.0f) / dt;
          return x * x + x + x + 1.0f;
        }
        return 0.0f;
      };

      auto osc_sample = [&](int wave, float ph, float dt, float pw) -> float {
        switch (wave) {
          case 0: { // Sawtooth (PolyBLEP)
            float s = 2.0f * ph - 1.0f;
            return s - poly_blep(ph, dt);
          }
          case 1: { // Minimoog Sharktooth (Triangle + Saw hybrid)
            float saw = (2.0f * ph - 1.0f) - poly_blep(ph, dt);
            float tri = 1.0f - 4.0f * std::fabs(ph - 0.5f);
            return 0.55f * saw + 0.45f * tri;
          }
          case 2: { // Pulse / Square with PWM (PolyBLEP)
            float s = (ph < pw) ? 1.0f : -1.0f;
            s += poly_blep(ph, dt);
            float ph2 = ph - pw;
            if (ph2 < 0.0f) ph2 += 1.0f;
            s -= poly_blep(ph2, dt);
            return s;
          }
          case 3: // Triangle
            return 1.0f - 4.0f * std::fabs(ph - 0.5f);
          default: // Sine
            return std::sin(TWO_PI * ph);
        }
      };

      // Unpack global synth parameters
      const int   w1       = static_cast<int>(std::lround(v_pp[0]));
      const float oct1     = std::pow(2.0f, v_pp[1]);
      const float lvl1     = v_pp[2];
      const float base_pw  = std::clamp(v_pp[3], 0.05f, 0.95f);

      const int   w2       = static_cast<int>(std::lround(v_pp[4]));
      const float ratio2   = std::pow(2.0f, v_pp[5] + (v_pp[6] + v_pp[7] * 0.01f) / 12.0f);
      const float lvl2     = v_pp[8];

      const int   w3       = static_cast<int>(std::lround(v_pp[9]));
      const float ratio3   = std::pow(2.0f, v_pp[10] + (v_pp[11] * 0.01f) / 12.0f);
      const float lvl3     = v_pp[12];
      const bool  o3_kbd   = (v_pp[13] >= 0.5f);
      const float o3_lfo   = std::clamp(v_pp[14], 0.05f, 40.0f);

      const float ring_lvl  = v_pp[15];
      const float noise_lvl = v_pp[16];
      const float noise_col = std::clamp(v_pp[17], 0.0f, 1.0f);
      const float drive     = std::clamp(v_pp[18], 0.5f, 8.0f);

      const float base_cut  = std::clamp(v_pp[19], 20.0f, 18000.0f);
      const float res       = std::clamp(v_pp[20], 0.0f, 0.995f);
      const float f_env_amt = std::clamp(v_pp[21], -1.0f, 1.0f);
      const float f_kbd     = std::clamp(v_pp[22], 0.0f, 1.0f);

      auto env_coeff = [&](float sec) -> float {
        float t = std::max(0.001f, sec);
        return 1.0f - std::exp(-1.0f / (t * sr));
      };
      const float fa_c = env_coeff(v_pp[23] * 0.35f);
      const float fd_c = env_coeff(v_pp[24] * 0.35f);
      const float fs_l = std::clamp(v_pp[25], 0.0f, 1.0f);
      const float fr_c = env_coeff(v_pp[26] * 0.35f);

      const float aa_c = env_coeff(v_pp[27] * 0.35f);
      const float ad_c = env_coeff(v_pp[28] * 0.35f);
      const float as_l = std::clamp(v_pp[29], 0.0f, 1.0f);
      const float ar_c = env_coeff(v_pp[30] * 0.35f);

      const float glide_s  = std::max(0.0f, v_pp[31]);
      const float glide_c  = (glide_s > 0.0005f) ? (1.0f - std::exp(-1.0f / (glide_s * sr * 0.25f))) : 1.0f;
      const float bend_mul = std::pow(2.0f, (v_pp[32] * v_pp[33]) / 12.0f);
      const float mw_at    = std::clamp(v_pp[34] + v_pp[35], 0.0f, 1.5f);
      const float spread   = std::clamp(v_pp[36], 0.0f, 1.0f);
      const float rev_mix  = std::clamp(v_pp[37], 0.0f, 1.0f);
      const float rev_fb   = std::clamp(v_pp[38], 0.1f, 0.92f);
      const float master   = std::clamp(v_pp[39], 0.0f, 2.0f);
      const float vel_sens = std::clamp(v_pp[40], 0.0f, 1.0f);

      // Pin Matrix weights [src * 5 + dst]
      // src: 0=Osc3/LFO, 1=FiltEnv, 2=RingMod, 3=Noise, 4=MW+AT
      // dst: 0=Osc1Pitch, 1=Osc2Pitch, 2=Cutoff, 3=PWM, 4=VCA
      const float* M = v_pm;
      const float k_res = res * 3.94f;

      // Render each active polyphonic voice
      for (int vi = 0; vi < V; ++vi) {
        float* vs = v_pv + vi * 24;
        if (vs[0] < 0.5f) continue;

        bool  gate     = (vs[1] >= 0.5f);
        float note     = vs[2];
        float tgt_hz   = vs[3];
        float curr_hz  = vs[4];
        float vel      = vs[5];
        float ph1      = vs[6];
        float ph2      = vs[7];
        float ph3      = vs[8];
        int   a_stage  = static_cast<int>(vs[9]);
        float a_env    = vs[10];
        int   f_stage  = static_cast<int>(vs[11]);
        float f_env    = vs[12];
        float lp1      = vs[13];
        float lp2      = vs[14];
        float lp3      = vs[15];
        float lp4      = vs[16];
        float pb0      = vs[17];
        float pb1      = vs[18];
        float pb2      = vs[19];
        float pan      = vs[20] * spread;
        uint32_t rng   = static_cast<uint32_t>(vs[23]);
        if (rng == 0u) rng = 2463534242u ^ static_cast<uint32_t>(vi * 97531 + 1337);

        const float vel_gain = (1.0f - vel_sens) + vel_sens * vel;
        const float pan_l = std::cos((pan * 0.5f + 0.5f) * (PI * 0.5f));
        const float pan_r = std::sin((pan * 0.5f + 0.5f) * (PI * 0.5f));
        const float kbd_oct = (note - 60.0f) / 12.0f;

        for (int i = 0; i < N; ++i) {
          // 1. Exponential Glide / Portamento
          curr_hz += glide_c * (tgt_hz - curr_hz);
          float base_f = curr_hz * bend_mul;

          // 2. Amp & Filter ADSR Envelopes (analog exponential curves)
          if (gate) {
            if (a_stage == 1) {
              a_env += aa_c * (1.22f - a_env);
              if (a_env >= 1.0f) { a_env = 1.0f; a_stage = 2; }
            } else if (a_stage == 2) {
              a_env += ad_c * (as_l - a_env);
              if (std::fabs(a_env - as_l) < 1e-4f) { a_env = as_l; a_stage = 3; }
            } else if (a_stage == 3) {
              a_env += ad_c * (as_l - a_env);
            }
            if (f_stage == 1) {
              f_env += fa_c * (1.22f - f_env);
              if (f_env >= 1.0f) { f_env = 1.0f; f_stage = 2; }
            } else if (f_stage == 2) {
              f_env += fd_c * (fs_l - f_env);
              if (std::fabs(f_env - fs_l) < 1e-4f) { f_env = fs_l; f_stage = 3; }
            } else if (f_stage == 3) {
              f_env += fd_c * (fs_l - f_env);
            }
          } else {
            a_stage = 4;
            f_stage = 4;
            a_env += ar_c * (0.0f - a_env);
            f_env += fr_c * (0.0f - f_env);
          }

          // 3. White / Pink Noise Source (fast Xorshift32)
          rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
          float white = static_cast<float>(static_cast<int32_t>(rng)) * (1.0f / 2147483648.0f);
          pb0 = 0.99765f * pb0 + white * 0.0990460f;
          pb1 = 0.96300f * pb1 + white * 0.2965164f;
          pb2 = 0.57000f * pb2 + white * 1.0526913f;
          float pink = (pb0 + pb1 + pb2 + white * 0.1848f) * 0.28f;
          float nsig = white * (1.0f - noise_col) + pink * noise_col;

          // 4. Osc 3 (Audio oscillator OR free-running LFO!)
          float f3 = o3_kbd ? (base_f * ratio3) : o3_lfo;
          float dt3 = std::clamp(f3 * inv_sr, 0.0f, 0.45f);
          float s3 = osc_sample(w3, ph3, dt3, 0.5f);
          ph3 += dt3; if (ph3 >= 1.0f) ph3 -= 1.0f;

          // 5. Pin Matrix Modulation (Pitch & PWM pre-oscillator)
          // Note: RingMod feedback uses previous sample approximation via osc1*osc2 below
          float mod_p1 = M[0*5+0] * s3 + M[1*5+0] * f_env + M[3*5+0] * nsig * 0.35f + M[4*5+0] * mw_at * s3;
          float mod_p2 = M[0*5+1] * s3 + M[1*5+1] * f_env + M[3*5+1] * nsig * 0.35f + M[4*5+1] * mw_at * s3;
          float mod_pw = M[0*5+3] * s3 + M[1*5+3] * f_env + M[3*5+3] * nsig * 0.2f  + M[4*5+3] * mw_at;

          float f1 = std::clamp(base_f * oct1 * std::pow(2.0f, mod_p1 * 0.5f), 8.0f, sr * 0.45f);
          float f2 = std::clamp(base_f * ratio2 * std::pow(2.0f, mod_p2 * 0.5f), 8.0f, sr * 0.45f);
          float dt1 = f1 * inv_sr;
          float dt2 = f2 * inv_sr;
          float pw  = std::clamp(base_pw + mod_pw * 0.38f, 0.05f, 0.95f);

          float s1 = osc_sample(w1, ph1, dt1, pw);
          float s2 = osc_sample(w2, ph2, dt2, pw);
          ph1 += dt1; if (ph1 >= 1.0f) ph1 -= 1.0f;
          ph2 += dt2; if (ph2 >= 1.0f) ph2 -= 1.0f;

          // 6. EMS VCS3 Ring Modulator (Osc1 * Osc2 with soft diode warmth)
          float sring = std::tanh(1.25f * s1 * s2);

          // 7. Mixer + Minimoog CP3 Overdrive
          float mix = s1 * lvl1 + s2 * lvl2 + (o3_kbd ? s3 * lvl3 : 0.0f)
                    + sring * ring_lvl + nsig * noise_lvl;
          float driven = std::tanh(mix * drive * 0.65f);

          // 8. Pin Matrix Modulation (Filter Cutoff & VCA)
          float mod_cut = M[0*5+2] * s3 + M[1*5+2] * f_env + M[2*5+2] * sring
                        + M[3*5+2] * nsig * 0.5f + M[4*5+2] * mw_at;
          float mod_vca = M[0*5+4] * s3 + M[1*5+4] * f_env + M[2*5+4] * sring
                        + M[3*5+4] * nsig * 0.4f + M[4*5+4] * mw_at;

          float cut_oct = f_env * f_env_amt * 5.0f + kbd_oct * f_kbd + mod_cut * 3.0f;
          float fc = std::clamp(base_cut * std::pow(2.0f, cut_oct), 22.0f, sr * 0.42f);

          // 9. 24 dB/oct Nonlinear 4-Pole Moog Transistor Ladder Filter (2x oversampled)
          float alpha = 1.0f - std::exp(-PI * fc * inv_sr); // 2x oversampled pole coeff
          float comp  = 1.0f + 0.28f * k_res;
          for (int os = 0; os < 2; ++os) {
            float u = std::tanh(driven * comp - k_res * lp4);
            lp1 += alpha * (u - std::tanh(lp1));
            lp2 += alpha * (std::tanh(lp1) - std::tanh(lp2));
            lp3 += alpha * (std::tanh(lp2) - std::tanh(lp3));
            lp4 += alpha * (std::tanh(lp3) - std::tanh(lp4));
          }

          // 10. VCA + Stereo Voice Panning
          float vca_mod = std::clamp(1.0f + mod_vca * 0.5f, 0.0f, 1.8f);
          float vout = lp4 * a_env * vel_gain * vca_mod * 0.34f;
          outL[i] += vout * pan_l;
          outR[i] += vout * pan_r;
        }

        // Deactivate voice once VCA envelope has fully decayed after release
        if (!gate && a_env < 1e-4f) {
          vs[0] = 0.0f;
          a_env = 0.0f; f_env = 0.0f;
          lp1 = lp2 = lp3 = lp4 = 0.0f;
          a_stage = 0; f_stage = 0;
        }
        vs[4]  = curr_hz;
        vs[6]  = ph1; vs[7] = ph2; vs[8] = ph3;
        vs[9]  = static_cast<float>(a_stage); vs[10] = a_env;
        vs[11] = static_cast<float>(f_stage); vs[12] = f_env;
        vs[13] = lp1; vs[14] = lp2; vs[15] = lp3; vs[16] = lp4;
        vs[17] = pb0; vs[18] = pb1; vs[19] = pb2;
        vs[23] = static_cast<float>(rng & 0x7FFFFFu);
      }

      // 11. EMS VCS3 Stereo Spring Reverb Tank (4 parallel combs + 2 series allpasses per ch)
      constexpr int cL_len[4] = {1557, 1617, 1491, 1422};
      constexpr int cR_len[4] = {1580, 1640, 1514, 1445};
      constexpr int aL_len[2] = {556, 441};
      constexpr int aR_len[2] = {579, 464};
      constexpr int cL_off[4] = {16, 1600, 3250, 4780};
      constexpr int cR_off[4] = {6240, 7850, 9520, 11060};
      constexpr int aL_off[2] = {12550, 13150};
      constexpr int aR_off[2] = {13650, 14270};

      int idx_cL[4], idx_cR[4], idx_aL[2], idx_aR[2];
      for (int c = 0; c < 4; ++c) {
        idx_cL[c] = static_cast<int>(v_pr[c]);
        idx_cR[c] = static_cast<int>(v_pr[4 + c]);
      }
      for (int a = 0; a < 2; ++a) {
        idx_aL[a] = static_cast<int>(v_pr[8 + a]);
        idx_aR[a] = static_cast<int>(v_pr[10 + a]);
      }
      float dampL = v_pr[12], dampR = v_pr[13];
      const float dry_g = 1.0f - 0.35f * rev_mix;

      for (int i = 0; i < N; ++i) {
        float inL = outL[i], inR = outR[i];
        if (rev_mix > 0.001f) {
          float mono_in = 0.5f * (inL + inR);
          float sumL = 0.0f, sumR = 0.0f;
          for (int c = 0; c < 4; ++c) {
            int pL = cL_off[c] + idx_cL[c];
            float yL = v_pr[pL];
            dampL = yL * 0.72f + dampL * 0.28f;
            v_pr[pL] = mono_in + dampL * rev_fb;
            sumL += yL;
            if (++idx_cL[c] >= cL_len[c]) idx_cL[c] = 0;

            int pR = cR_off[c] + idx_cR[c];
            float yR = v_pr[pR];
            dampR = yR * 0.72f + dampR * 0.28f;
            v_pr[pR] = mono_in + dampR * rev_fb;
            sumR += yR;
            if (++idx_cR[c] >= cR_len[c]) idx_cR[c] = 0;
          }
          sumL *= 0.25f; sumR *= 0.25f;
          for (int a = 0; a < 2; ++a) {
            int pL = aL_off[a] + idx_aL[a];
            float bufL = v_pr[pL];
            float oL = -sumL + bufL;
            v_pr[pL] = sumL + bufL * 0.52f;
            sumL = oL;
            if (++idx_aL[a] >= aL_len[a]) idx_aL[a] = 0;

            int pR = aR_off[a] + idx_aR[a];
            float bufR = v_pr[pR];
            float oR = -sumR + bufR;
            v_pr[pR] = sumR + bufR * 0.52f;
            sumR = oR;
            if (++idx_aR[a] >= aR_len[a]) idx_aR[a] = 0;
          }
          inL = inL * dry_g + sumL * rev_mix * 0.75f;
          inR = inR * dry_g + sumR * rev_mix * 0.75f;
        }
        // Warm analog output bus soft-clipper
        outL[i] = std::tanh(inL * master);
        outR[i] = std::tanh(inR * master);
      }

      for (int c = 0; c < 4; ++c) {
        v_pr[c]     = static_cast<float>(idx_cL[c]);
        v_pr[4 + c] = static_cast<float>(idx_cR[c]);
      }
      for (int a = 0; a < 2; ++a) {
        v_pr[8 + a]  = static_cast<float>(idx_aL[a]);
        v_pr[10 + a] = static_cast<float>(idx_aR[a]);
      }
      v_pr[12] = dampL; v_pr[13] = dampR;
    }")))

;; Fast C++17 voice trigger & release helpers (avoid per-scalar Scheme indexing overhead)
(define-native (%analog-voice-trigger!
                (voices tensor) (vi int64) (note float32)
                (target_hz float32) (start_hz float32) (vel float32)
                (pan float32) (age float32) -> void)
  (let ((pv (tensor-data-f32 voices)))
    (c-inline "{
      float* vs = v_pv + v_vi * 24;
      bool was_active = (vs[0] >= 0.5f);
      vs[0]  = 1.0f;
      vs[1]  = 1.0f;
      vs[2]  = v_note;
      vs[3]  = v_target_hz;
      vs[4]  = (v_start_hz > 0.0f) ? v_start_hz : v_target_hz;
      vs[5]  = v_vel;
      if (!was_active) {
        vs[6] = 0.0f; vs[7] = 0.13f; vs[8] = 0.27f;
        vs[13] = vs[14] = vs[15] = vs[16] = 0.0f;
      }
      vs[9]  = 1.0f; // A-stage = Attack
      vs[11] = 1.0f; // F-stage = Attack
      vs[20] = v_pan;
      vs[21] = v_age;
      vs[22] = 0.0f;
    }")))

(define-native (%analog-voice-release! (voices tensor) (vi int64) -> void)
  (let ((pv (tensor-data-f32 voices)))
    (c-inline "{
      float* vs = v_pv + v_vi * 24;
      vs[1]  = 0.0f;
      vs[22] = 0.0f;
    }")))

(define-native (%analog-voice-sustain-hold! (voices tensor) (vi int64) -> void)
  (let ((pv (tensor-data-f32 voices)))
    (c-inline "{
      float* vs = v_pv + v_vi * 24;
      vs[22] = 1.0f;
    }")))

(define-native (%analog-set-f32! (t tensor) (idx int64) (val float32) -> void)
  (let ((p (tensor-data-f32 t)))
    (aset! p idx val)))

(define-native (%analog-get-f32 (t tensor) (idx int64) -> float32)
  (let ((p (tensor-data-f32 t)))
    (aref p idx)))

;; ==================== 8 Classic Minimoog & EMS VCS3 Presets ====================

(define *analog-presets*
  (list
    ;; 0: Minimoog Brass
    (list "Minimoog Brass"
          '((osc1-wave 0) (osc1-oct 0) (osc1-level 0.85) (osc1-pw 0.5)
            (osc2-wave 0) (osc2-oct 0) (osc2-semi 0) (osc2-detune 11.0) (osc2-level 0.82)
            (osc3-wave 2) (osc3-oct -1) (osc3-detune -6.0) (osc3-level 0.35)
            (osc3-kbd-track 1) (osc3-lfo-hz 4.5)
            (ring-level 0.0) (noise-level 0.03) (noise-color 0.5) (drive 1.8)
            (cutoff 520.0) (resonance 0.30) (filter-env-amt 0.62) (filter-kbd 0.55)
            (f-attack 0.045) (f-decay 0.42) (f-sustain 0.35) (f-release 0.35)
            (a-attack 0.025) (a-decay 0.25) (a-sustain 0.82) (a-release 0.38)
            (glide 0.015) (stereo-spread 0.55) (reverb-mix 0.24) (reverb-decay 0.72)
            (master-gain 0.95) (vel-sens 0.65))
          '((4 2 0.35))) ;; MW+AT -> Cutoff

    ;; 1: Lucky Man Lead (Classic 3-Osc Minimoog Model D)
    (list "Lucky Man Lead"
          '((osc1-wave 1) (osc1-oct 0) (osc1-level 0.90) (osc1-pw 0.45)
            (osc2-wave 0) (osc2-oct 0) (osc2-semi 0) (osc2-detune 8.0) (osc2-level 0.85)
            (osc3-wave 4) (osc3-oct 0) (osc3-detune 0.0) (osc3-level 0.0)
            (osc3-kbd-track 0) (osc3-lfo-hz 5.6)
            (ring-level 0.0) (noise-level 0.02) (noise-color 0.2) (drive 2.4)
            (cutoff 1400.0) (resonance 0.42) (filter-env-amt 0.45) (filter-kbd 0.7)
            (f-attack 0.01) (f-decay 0.30) (f-sustain 0.55) (f-release 0.25)
            (a-attack 0.008) (a-decay 0.15) (a-sustain 0.90) (a-release 0.28)
            (glide 0.085) (stereo-spread 0.30) (reverb-mix 0.28) (reverb-decay 0.76)
            (master-gain 0.95) (vel-sens 0.50))
          '((4 0 0.22) (4 1 0.22))) ;; MW+AT * LFO -> Vibrato on Osc1 & Osc2

    ;; 2: VCS3 Cosmic Pad (Ring Mod + Pin Matrix + Spring Reverb)
    (list "VCS3 Cosmic Pad"
          '((osc1-wave 2) (osc1-oct 0) (osc1-level 0.65) (osc1-pw 0.38)
            (osc2-wave 3) (osc2-oct 0) (osc2-semi 7) (osc2-detune 6.0) (osc2-level 0.50)
            (osc3-wave 4) (osc3-oct 0) (osc3-detune 0.0) (osc3-level 0.0)
            (osc3-kbd-track 0) (osc3-lfo-hz 0.65)
            (ring-level 0.38) (noise-level 0.06) (noise-color 0.8) (drive 1.4)
            (cutoff 480.0) (resonance 0.55) (filter-env-amt 0.48) (filter-kbd 0.45)
            (f-attack 0.75) (f-decay 1.20) (f-sustain 0.50) (f-release 1.40)
            (a-attack 0.55) (a-decay 0.80) (a-sustain 0.78) (a-release 1.60)
            (glide 0.04) (stereo-spread 0.85) (reverb-mix 0.55) (reverb-decay 0.86)
            (master-gain 0.95) (vel-sens 0.60))
          '((0 2 0.28) (0 3 0.65) (4 2 0.40))) ;; Osc3 LFO -> Cutoff & PWM

    ;; 3: On The Run (EMS VCS3 Pulsing Resonant Sequence)
    (list "VCS3 On The Run"
          '((osc1-wave 0) (osc1-oct -1) (osc1-level 0.88) (osc1-pw 0.5)
            (osc2-wave 2) (osc2-oct 0) (osc2-semi 0) (osc2-detune 14.0) (osc2-level 0.55)
            (osc3-wave 3) (osc3-oct 0) (osc3-detune 0.0) (osc3-level 0.0)
            (osc3-kbd-track 0) (osc3-lfo-hz 6.8)
            (ring-level 0.15) (noise-level 0.18) (noise-color 0.25) (drive 2.6)
            (cutoff 380.0) (resonance 0.78) (filter-env-amt 0.70) (filter-kbd 0.5)
            (f-attack 0.004) (f-decay 0.16) (f-sustain 0.12) (f-release 0.14)
            (a-attack 0.003) (a-decay 0.18) (a-sustain 0.35) (a-release 0.18)
            (glide 0.0) (stereo-spread 0.45) (reverb-mix 0.32) (reverb-decay 0.78)
            (master-gain 0.95) (vel-sens 0.75))
          '((0 2 0.35) (3 2 0.15))) ;; LFO & Noise -> Cutoff

    ;; 4: Funk Minimoog Bass
    (list "Funk Moog Bass"
          '((osc1-wave 0) (osc1-oct -1) (osc1-level 0.95) (osc1-pw 0.5)
            (osc2-wave 2) (osc2-oct -1) (osc2-semi 0) (osc2-detune -9.0) (osc2-level 0.85)
            (osc3-wave 3) (osc3-oct -2) (osc3-detune 0.0) (osc3-level 0.55)
            (osc3-kbd-track 1) (osc3-lfo-hz 4.0)
            (ring-level 0.0) (noise-level 0.0) (noise-color 0.5) (drive 3.1)
            (cutoff 210.0) (resonance 0.45) (filter-env-amt 0.78) (filter-kbd 0.35)
            (f-attack 0.003) (f-decay 0.22) (f-sustain 0.15) (f-release 0.12)
            (a-attack 0.002) (a-decay 0.28) (a-sustain 0.65) (a-release 0.14)
            (glide 0.02) (stereo-spread 0.15) (reverb-mix 0.08) (reverb-decay 0.55)
            (master-gain 1.05) (vel-sens 0.70))
          '((4 2 0.45)))

    ;; 5: VCS3 Sci-Fi Bells (Heavy Ring Modulator + Spring Tank)
    (list "VCS3 Ring Bells"
          '((osc1-wave 4) (osc1-oct 0) (osc1-level 0.25) (osc1-pw 0.5)
            (osc2-wave 4) (osc2-oct 1) (osc2-semi 5) (osc2-detune 22.0) (osc2-level 0.20)
            (osc3-wave 4) (osc3-oct 0) (osc3-detune 0.0) (osc3-level 0.0)
            (osc3-kbd-track 0) (osc3-lfo-hz 3.2)
            (ring-level 0.95) (noise-level 0.02) (noise-color 0.3) (drive 1.5)
            (cutoff 2800.0) (resonance 0.62) (filter-env-amt 0.50) (filter-kbd 0.75)
            (f-attack 0.002) (f-decay 0.85) (f-sustain 0.15) (f-release 0.90)
            (a-attack 0.002) (a-decay 1.10) (a-sustain 0.18) (a-release 1.25)
            (glide 0.0) (stereo-spread 0.80) (reverb-mix 0.58) (reverb-decay 0.88)
            (master-gain 0.95) (vel-sens 0.80))
          '((2 2 0.25) (0 4 0.25))) ;; RingMod -> Cutoff, LFO -> VCA tremolo

    ;; 6: Warm Poly Strings
    (list "Warm Poly Strings"
          '((osc1-wave 2) (osc1-oct 0) (osc1-level 0.75) (osc1-pw 0.42)
            (osc2-wave 0) (osc2-oct 0) (osc2-semi 0) (osc2-detune 14.0) (osc2-level 0.70)
            (osc3-wave 4) (osc3-oct 0) (osc3-detune 0.0) (osc3-level 0.0)
            (osc3-kbd-track 0) (osc3-lfo-hz 2.1)
            (ring-level 0.0) (noise-level 0.01) (noise-color 0.9) (drive 1.35)
            (cutoff 1100.0) (resonance 0.18) (filter-env-amt 0.35) (filter-kbd 0.65)
            (f-attack 0.38) (f-decay 0.65) (f-sustain 0.65) (f-release 0.75)
            (a-attack 0.32) (a-decay 0.40) (a-sustain 0.82) (a-release 0.85)
            (glide 0.0) (stereo-spread 0.90) (reverb-mix 0.45) (reverb-decay 0.82)
            (master-gain 0.90) (vel-sens 0.55))
          '((0 3 0.72) (0 1 0.04))) ;; LFO -> PWM & subtle Osc2 chorus

    ;; 7: Acid Self-Oscillating Ladder
    (list "Acid Ladder"
          '((osc1-wave 0) (osc1-oct -1) (osc1-level 0.95) (osc1-pw 0.5)
            (osc2-wave 2) (osc2-oct -1) (osc2-semi 0) (osc2-detune 5.0) (osc2-level 0.45)
            (osc3-wave 0) (osc3-oct 0) (osc3-detune 0.0) (osc3-level 0.0)
            (osc3-kbd-track 0) (osc3-lfo-hz 3.0)
            (ring-level 0.05) (noise-level 0.01) (noise-color 0.0) (drive 3.8)
            (cutoff 190.0) (resonance 0.88) (filter-env-amt 0.88) (filter-kbd 0.45)
            (f-attack 0.002) (f-decay 0.24) (f-sustain 0.08) (f-release 0.16)
            (a-attack 0.002) (a-decay 0.30) (a-sustain 0.60) (a-release 0.16)
            (glide 0.055) (stereo-spread 0.35) (reverb-mix 0.20) (reverb-decay 0.70)
            (master-gain 0.95) (vel-sens 0.80))
          '((4 2 0.55)))))

;; ==================== Polyphonic AnalogSynth OOP Class ====================

(define-class AnalogSynth ()
  "Polyphonic Minimoog Model D / EMS VCS3 Analog Synthesizer with native C++17 DSP and MIDI I/O."
  (fields (sr 48000)
          (max-voices 8)
          (preset-index 0)
          (midi-channel 0)
          (midi-out #f)
          (midi-thru? #f)
          (sustain? #f)
          (last-hz 0.0)
          (age-counter 0.0)
          (on-param-cb #f)
          params-t voices-t matrix-t reverb-t out-buf
          (out-buf-len 0))

  (constructor args
    "Create an AnalogSynth: (AnalogSynth [sr=48000] [max-voices=8])."
    (when (>= (length args) 1) (setq sr (car args)))
    (when (>= (length args) 2) (setq max-voices (cadr args)))
    (setq params-t (tensor-zeros (list %as-num-params) 'dtype 'float32)
          voices-t (tensor-zeros (list max-voices %as-voice-stride) 'dtype 'float32)
          matrix-t (tensor-zeros '(5 5) 'dtype 'float32)
          reverb-t (tensor-zeros (list %as-reverb-size) 'dtype 'float32)
          out-buf  (tensor-zeros '(2 256) 'dtype 'float32)
          out-buf-len 256)
    ;; Default bend-range = 2 semitones
    (%analog-set-f32! params-t (analog-param-index 'bend-range) 2.0)
    (self 'load-preset! 0))

  ;; ---- MIDI Output attachment ----
  (method (set-midi-out! port)
    "Attach a `MidiPort`/`MidiOut` to mirror played notes, CC edits, and optional MIDI Thru."
    (setq midi-out port)
    self)

  (method (set-midi-thru! enabled?)
    "Enable or disable forwarding incoming MIDI events directly to `midi-out`."
    (setq midi-thru? (if enabled? #t #f))
    self)

  (method (on-param-change cb)
    "Register callback `(lambda (param-sym value) ...)` fired when MIDI CC / preset changes a param."
    (setq on-param-cb cb)
    self)

  ;; ---- Parameter & Pin Matrix Access ----
  (method (set-param! name val . rest)
    "Set synthesizer parameter `name` to numeric `val`. Optional [emit-midi?=#f]."
    (let ((idx (analog-param-index name))
          (emit? (if (null? rest) #f (car rest))))
      (%analog-set-f32! params-t idx val)
      (when (and emit? midi-out)
        (self '%emit-param-cc! name val))
      self))

  (method (get-param name)
    "Return current float value of synthesizer parameter `name`."
    (%analog-get-f32 params-t (analog-param-index name)))

  (method (set-pin! src dst gain)
    "Patch EMS VCS3 Pin Matrix connection from `src` (0..4) to `dst` (0..4) with `gain` (-1..+1)."
    (%analog-set-f32! matrix-t (+ (* src 5) dst) gain)
    self)

  (method (get-pin src dst)
    "Return current EMS VCS3 Pin Matrix gain at `(src, dst)`."
    (%analog-get-f32 matrix-t (+ (* src 5) dst)))

  (method (clear-matrix!)
    "Remove all pins from the EMS VCS3 5x5 modulation matrix."
    (for* (i 0 25) (%analog-set-f32! matrix-t i 0.0))
    self)

  ;; ---- Presets ----
  (method (preset-names)
    "Return list of built-in analog preset names."
    (map car *analog-presets*))

  (method (preset-name)
    "Return name of the currently active preset."
    (car (list-ref *analog-presets* preset-index)))

  (method (load-preset! idx)
    "Load built-in analog preset `idx` (0..7)."
    (let* ((n (length *analog-presets*))
           (k (% (max 0 idx) n))
           (entry (list-ref *analog-presets* k))
           (plist (cadr entry))
           (pins  (caddr entry)))
      (setq preset-index k)
      (self 'clear-matrix!)
      (for-each (lambda (kv)
                  (self 'set-param! (car kv) (cadr kv)))
                plist)
      (for-each (lambda (pin)
                  (self 'set-pin! (car pin) (cadr pin) (caddr pin)))
                pins)
      (when on-param-cb (on-param-cb 'preset k))
      self))

  ;; ---- Polyphonic Voice Allocation ----
  (method (active-voice-count)
    "Return number of currently sounding voices."
    (let ((cnt 0))
      (for* (vi 0 max-voices)
        (when (>= (%analog-get-f32 voices-t (* vi %as-voice-stride)) 0.5)
          (setq cnt (+ cnt 1))))
      cnt))

  (method (%alloc-voice note)
    ;; Priority: 1) same note already playing (retrigger), 2) free slot,
    ;; 3) quietest released voice, 4) oldest sounding voice
    (let ((same -1) (free -1) (best-rel -1) (best-rel-env 9e9)
          (oldest 0) (oldest-age 9e18))
      (for* (vi 0 max-voices)
        (let* ((base (* vi %as-voice-stride))
               (act  (%analog-get-f32 voices-t base))
               (gate (%analog-get-f32 voices-t (+ base 1)))
               (vn   (%analog-get-f32 voices-t (+ base 2)))
               (aenv (%analog-get-f32 voices-t (+ base 10)))
               (age  (%analog-get-f32 voices-t (+ base 21))))
          (when (and (>= act 0.5) (= (inexact->exact (round vn)) note))
            (setq same vi))
          (when (and (< act 0.5) (= free -1))
            (setq free vi))
          (when (and (>= act 0.5) (< gate 0.5) (< aenv best-rel-env))
            (setq best-rel vi best-rel-env aenv))
          (when (< age oldest-age)
            (setq oldest vi oldest-age age))))
      (cond ((>= same 0) same)
            ((>= free 0) free)
            ((>= best-rel 0) best-rel)
            (else oldest))))

  (method (note-on! note . rest)
    "Trigger a polyphonic voice for MIDI `note` (int or 'A4) with optional [vel=100] [emit-midi?=#f]."
    (let* ((n     (note->midi note))
           (vel   (if (>= (length rest) 1) (car rest) 100))
           (emit? (if (>= (length rest) 2) (cadr rest) #f)))
      (if (<= vel 0)
          (self 'note-off! n emit?)
          (let* ((vi   (self '%alloc-voice n))
                 (hz   (midi->hz n))
                 (v01  (max 0.05 (min 1.0 (/ (exact->inexact vel) 127.0))))
                 ;; Distribute voice stereo pan smoothly across [-0.85, +0.85]
                 (pan  (if (<= max-voices 1) 0.0
                           (- (* 1.7 (/ (exact->inexact vi) (- max-voices 1))) 0.85)))
                 (start-hz (if (> last-hz 0.0) last-hz hz)))
            (setq age-counter (+ age-counter 1.0))
            (%analog-voice-trigger! voices-t vi n hz start-hz v01 pan age-counter)
            (setq last-hz hz)
            (when (and emit? midi-out)
              (midi-out 'note-on! midi-channel n vel))))
      self))

  (method (note-off! note . rest)
    "Release any voice playing MIDI `note` (respects Sustain Pedal CC 64). Optional [emit-midi?=#f]."
    (let* ((n     (note->midi note))
           (emit? (if (null? rest) #f (car rest))))
      (for* (vi 0 max-voices)
        (let* ((base (* vi %as-voice-stride))
               (act  (%analog-get-f32 voices-t base))
               (gate (%analog-get-f32 voices-t (+ base 1)))
               (vn   (%analog-get-f32 voices-t (+ base 2))))
          (when (and (>= act 0.5) (>= gate 0.5) (= (inexact->exact (round vn)) n))
            (if sustain?
                (%analog-voice-sustain-hold! voices-t vi)
                (%analog-voice-release! voices-t vi)))))
      (when (and emit? midi-out)
        (midi-out 'note-off! midi-channel n 0))
      self))

  (method (set-sustain! down?)
    "Set sustain pedal state (MIDI CC 64)."
    (setq sustain? (if down? #t #f))
    (when (not sustain?)
      (for* (vi 0 max-voices)
        (let* ((base (* vi %as-voice-stride))
               (held (%analog-get-f32 voices-t (+ base 22))))
          (when (>= held 0.5)
            (%analog-voice-release! voices-t vi)))))
    self)

  (method (all-notes-off! . rest)
    "Release all currently sounding voices. Optional [emit-midi?=#f]."
    (let ((emit? (if (null? rest) #f (car rest))))
      (setq sustain? #f)
      (for* (vi 0 max-voices)
        (%analog-voice-release! voices-t vi))
      (when (and emit? midi-out)
        (midi-out 'all-notes-off! midi-channel))
      self))

  ;; ---- Bidirectional MIDI CC Mapping ----
  (method (%emit-param-cc! name val)
    (when midi-out
      (let ((cc-val
             (case name
               ((mod-wheel)      (list 1  (inexact->exact (round (* 127.0 (max 0.0 (min 1.0 val)))))))
               ((glide)          (list 5  (inexact->exact (round (* 127.0 (max 0.0 (min 1.0 (/ val 0.5))))))))
               ((master-gain)    (list 7  (inexact->exact (round (* 127.0 (max 0.0 (min 1.0 (/ val 1.5))))))))
               ((resonance)      (list 71 (inexact->exact (round (* 127.0 (max 0.0 (min 1.0 val)))))))
               ((a-release)      (list 72 (inexact->exact (round (* 127.0 (max 0.0 (min 1.0 (/ val 3.0))))))))
               ((a-attack)       (list 73 (inexact->exact (round (* 127.0 (max 0.0 (min 1.0 (/ val 2.0))))))))
               ((cutoff)         (list 74 (inexact->exact (round (* 127.0 (max 0.0 (min 1.0 (/ (log (/ (max 20.0 val) 20.0)) (log 900.0)))))))))
               ((f-decay)        (list 75 (inexact->exact (round (* 127.0 (max 0.0 (min 1.0 (/ val 3.0))))))))
               ((osc3-lfo-hz)    (list 76 (inexact->exact (round (* 127.0 (max 0.0 (min 1.0 (/ val 20.0))))))))
               ((filter-env-amt) (list 77 (inexact->exact (round (* 127.0 (max 0.0 (min 1.0 (* 0.5 (+ val 1.0)))))))))
               ((drive)          (list 78 (inexact->exact (round (* 127.0 (max 0.0 (min 1.0 (/ (- val 1.0) 4.0))))))))
               ((ring-level)     (list 79 (inexact->exact (round (* 127.0 (max 0.0 (min 1.0 val)))))))
               ((reverb-mix)     (list 91 (inexact->exact (round (* 127.0 (max 0.0 (min 1.0 val)))))))
               (else #f))))
        (when cc-val
          (midi-out 'cc! midi-channel (car cc-val) (cadr cc-val))))))

  (method (handle-midi! ev)
    "Process a MIDI event from `(midi 'poll)`: note-on, note-off, cc, pitch-bend, aftertouch, program-change."
    (when (pair? ev)
      (let ((kind (car ev)))
        (case kind
          ((note-on)
           (let ((ch (cadr ev)) (n (caddr ev)) (vel (cadddr ev)))
             (self 'note-on! n vel #f)
             (when (and midi-thru? midi-out) (midi-out 'note-on! ch n vel))))
          ((note-off)
           (let ((ch (cadr ev)) (n (caddr ev)) (vel (cadddr ev)))
             (self 'note-off! n #f)
             (when (and midi-thru? midi-out) (midi-out 'note-off! ch n vel))))
          ((pitch-bend)
           (let* ((ch (cadr ev)) (v (caddr ev))
                  (norm (/ (exact->inexact v) 8192.0)))
             (self 'set-param! 'pitch-bend norm)
             (when (and midi-thru? midi-out) (midi-out 'pitch-bend! ch v))))
          ((aftertouch)
           (let* ((ch (cadr ev)) (p (caddr ev))
                  (norm (/ (exact->inexact p) 127.0)))
             (self 'set-param! 'aftertouch norm)
             (when (and midi-thru? midi-out) (midi-out 'aftertouch! ch p))))
          ((program-change)
           (let ((ch (cadr ev)) (prog (caddr ev)))
             (self 'load-preset! prog)
             (when (and midi-thru? midi-out) (midi-out 'program-change! ch prog))))
          ((cc)
           (let* ((ch (cadr ev)) (cc (caddr ev)) (v (cadddr ev))
                  (u (/ (exact->inexact v) 127.0)))
             (case cc
               ((1)  (self 'set-param! 'mod-wheel u) (when on-param-cb (on-param-cb 'mod-wheel u)))
               ((5)  (let ((g (* u 0.5))) (self 'set-param! 'glide g) (when on-param-cb (on-param-cb 'glide g))))
               ((7)  (let ((m (* u 1.5))) (self 'set-param! 'master-gain m) (when on-param-cb (on-param-cb 'master-gain m))))
               ((64) (self 'set-sustain! (>= v 64)))
               ((71) (self 'set-param! 'resonance (* u 0.98)) (when on-param-cb (on-param-cb 'resonance (* u 0.98))))
               ((72) (let ((r (+ 0.005 (* u 3.0)))) (self 'set-param! 'a-release r) (when on-param-cb (on-param-cb 'a-release r))))
               ((73) (let ((a (+ 0.002 (* u 2.0)))) (self 'set-param! 'a-attack a) (when on-param-cb (on-param-cb 'a-attack a))))
               ((74) (let ((fc (* 20.0 (** 900.0 u)))) (self 'set-param! 'cutoff fc) (when on-param-cb (on-param-cb 'cutoff fc))))
               ((75) (let ((d (+ 0.01 (* u 3.0)))) (self 'set-param! 'f-decay d) (when on-param-cb (on-param-cb 'f-decay d))))
               ((76) (let ((hz (+ 0.1 (* u 20.0)))) (self 'set-param! 'osc3-lfo-hz hz) (when on-param-cb (on-param-cb 'osc3-lfo-hz hz))))
               ((77) (let ((amt (- (* 2.0 u) 1.0))) (self 'set-param! 'filter-env-amt amt) (when on-param-cb (on-param-cb 'filter-env-amt amt))))
               ((78) (let ((dr (+ 1.0 (* u 4.0)))) (self 'set-param! 'drive dr) (when on-param-cb (on-param-cb 'drive dr))))
               ((79) (self 'set-param! 'ring-level u) (when on-param-cb (on-param-cb 'ring-level u)))
               ((91) (self 'set-param! 'reverb-mix u) (when on-param-cb (on-param-cb 'reverb-mix u)))
               ((120 123) (self 'all-notes-off!)))
             (when (and midi-thru? midi-out) (midi-out 'cc! ch cc v)))))))
    self)

  ;; ---- Real-Time Stereo Block Rendering ----
  (method (render frames)
    "Render `frames` stereo audio samples via native C++17 DSP; returns [2, frames] float32 PyTorch tensor."
    (when (not (= frames out-buf-len))
      (setq out-buf (tensor-zeros (list 2 frames) 'dtype 'float32)
            out-buf-len frames))
    (%analog-render-block! out-buf voices-t params-t matrix-t reverb-t frames max-voices sr)
    out-buf))
