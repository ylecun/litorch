;; lib/modular_dsp.scm — Differentiable Native C++17 DSP Primitives (Exact Reverse-Mode BPTT)
;;
;; Compiled via `define-native-autograd` (`g++ -O3 -march=native`) with content-hashed caching.
;; Every primitive accepts audio-rate `[N]` float32 PyTorch tensors (with `requires-grad #t`)
;; and computes exact analytical reverse-mode gradients in microseconds.
;;
;; Primitives:
;;   diff-slew   : Asymmetric Rise/Fall Slew Limiter (Buchla/Maths glide & AR function gen)
;;   diff-svf    : Cytomic Zero-Delay-Feedback 2-Pole SVF -> [3, N] (LP, BP, HP)
;;   diff-ladder : 24 dB/oct 2x-oversampled Nonlinear 4-Pole Moog Transistor Ladder Filter
;;   diff-adsr   : Exponential Analog ADSR Envelope Generator
;;   diff-delay  : Modulated Fractional-Sample Feedback Delay Line (Chorus/Echo/Comb/Karplus)

(import "compiler")

;; ==================== 1. Differentiable Asymmetric Slew Limiter ====================

(define-native-autograd (diff-slew (x tensor) (rise_t tensor) (fall_t tensor)
                                   (init_y tensor) (sr float32) -> tensor)
  "Differentiable asymmetric one-pole slew limiter (Rise/Fall in seconds) with exact BPTT."
  (save x rise_t fall_t init_y)
  (forward
    (let* ((xc (tensor-contiguous x))
           (rc (tensor-contiguous rise_t))
           (fc (tensor-contiguous fall_t))
           (ic (tensor-contiguous init_y))
           (n  (tensor-numel xc))
           (out (tensor-zeros-f32 n)))
      (c-inline "{
        const int64_t N = v_n;
        const float* px = v_xc.data_ptr<float>();
        const float* pr = v_rc.data_ptr<float>();
        const float* pf = v_fc.data_ptr<float>();
        float* po = v_out.data_ptr<float>();
        const int64_t nr = v_rc.numel(), nf = v_fc.numel();
        float y = v_ic.data_ptr<float>()[0];
        const float sr = v_sr;
        for (int64_t t = 0; t < N; ++t) {
          float rt = pr[nr == 1 ? 0 : t];
          float ft = pf[nf == 1 ? 0 : t];
          float d  = px[t] - y;
          float tau = (d >= 0.0f) ? std::max(rt, 1e-4f) : std::max(ft, 1e-4f);
          float a = 1.0f - std::exp(-1.0f / (tau * sr));
          y = y + a * d;
          po[t] = y;
        }
      }")
      out))
  (backward (grad_out)
    (let* ((xc (tensor-contiguous x))
           (rc (tensor-contiguous rise_t))
           (fc (tensor-contiguous fall_t))
           (ic (tensor-contiguous init_y))
           (go (tensor-contiguous grad_out))
           (n  (tensor-numel xc))
           (gx (tensor-zeros-like xc))
           (gr (tensor-zeros-like rc))
           (gf (tensor-zeros-like fc))
           (gi (tensor-zeros-like ic)))
      (c-inline "{
        const int64_t N = v_n;
        const float* px = v_xc.data_ptr<float>();
        const float* pr = v_rc.data_ptr<float>();
        const float* pf = v_fc.data_ptr<float>();
        const float* pg = v_go.data_ptr<float>();
        float* gx = v_gx.data_ptr<float>();
        float* gr = v_gr.data_ptr<float>();
        float* gf = v_gf.data_ptr<float>();
        float* gi = v_gi.data_ptr<float>();
        const int64_t nr = v_rc.numel(), nf = v_fc.numel();
        const float sr = v_sr;

        std::vector<float> y_prev(N), a_arr(N), tau_arr(N);
        std::vector<uint8_t> is_rise(N);
        float y = v_ic.data_ptr<float>()[0];
        for (int64_t t = 0; t < N; ++t) {
          y_prev[t] = y;
          float rt = pr[nr == 1 ? 0 : t];
          float ft = pf[nf == 1 ? 0 : t];
          float d = px[t] - y;
          bool rising = (d >= 0.0f);
          is_rise[t] = rising ? 1 : 0;
          float tau = rising ? std::max(rt, 1e-4f) : std::max(ft, 1e-4f);
          tau_arr[t] = tau;
          float a = 1.0f - std::exp(-1.0f / (tau * sr));
          a_arr[t] = a;
          y = y + a * d;
        }
        float adj = 0.0f;
        for (int64_t t = N - 1; t >= 0; --t) {
          adj += pg[t];
          float a = a_arr[t];
          float tau = tau_arr[t];
          gx[t] = adj * a;
          float ga = adj * (px[t] - y_prev[t]);
          float da_dtau = -(1.0f - a) / (tau * tau * sr);
          if (is_rise[t]) {
            int64_t ir = (nr == 1) ? 0 : t;
            if (pr[ir] > 1e-4f) gr[ir] += ga * da_dtau;
          } else {
            int64_t ifl = (nf == 1) ? 0 : t;
            if (pf[ifl] > 1e-4f) gf[ifl] += ga * da_dtau;
          }
          adj = adj * (1.0f - a);
        }
        gi[0] = adj;
      }")
      (grads gx gr gf gi))))

;; ==================== 2. Differentiable Cytomic TPT 2-Pole SVF ====================
;; Returns [3, N] tensor: row 0 = LP, row 1 = BP, row 2 = HP.

(define-native-autograd (diff-svf (x tensor) (fc_t tensor) (q_t tensor)
                                  (init_st tensor) (sr float32) -> tensor)
  "Differentiable time-varying Cytomic TPT 2-Pole State-Variable Filter returning [3, N] (LP, BP, HP)."
  (save x fc_t q_t init_st)
  (forward
    (let* ((xc (tensor-contiguous x))
           (fc (tensor-contiguous fc_t))
           (qc (tensor-contiguous q_t))
           (ic (tensor-contiguous init_st))
           (n  (tensor-numel xc))
           (out (c-inline "torch::zeros({3, v_n}, torch::kFloat32)")))
      (c-inline "{
        constexpr float PI = 3.14159265358979323846f;
        const int64_t N = v_n;
        const float* px = v_xc.data_ptr<float>();
        const float* pfc = v_fc.data_ptr<float>();
        const float* pq = v_qc.data_ptr<float>();
        const int64_t nfc = v_fc.numel(), nq = v_qc.numel();
        float* out_lp = v_out.data_ptr<float>();
        float* out_bp = out_lp + N;
        float* out_hp = out_lp + 2 * N;
        const float sr = v_sr;
        const float max_fc = 0.44f * sr;
        float ic1 = v_ic.data_ptr<float>()[0];
        float ic2 = v_ic.data_ptr<float>()[1];
        for (int64_t t = 0; t < N; ++t) {
          float f = std::clamp(pfc[nfc == 1 ? 0 : t], 15.0f, max_fc);
          float q = std::clamp(pq[nq == 1 ? 0 : t], 0.5f, 20.0f);
          float k = 1.0f / q;
          float g = std::tan(PI * f / sr);
          float a1 = 1.0f / (1.0f + g * (g + k));
          float a2 = g * a1;
          float a3 = g * a2;
          float v3 = px[t] - ic2;
          float v1 = a1 * ic1 + a2 * v3;
          float v2 = ic2 + a2 * ic1 + a3 * v3;
          float hp = px[t] - k * v1 - v2;
          ic1 = 2.0f * v1 - ic1;
          ic2 = 2.0f * v2 - ic2;
          out_lp[t] = v2;
          out_bp[t] = v1;
          out_hp[t] = hp;
        }
      }")
      out))
  (backward (grad_out)
    (let* ((xc (tensor-contiguous x))
           (fc (tensor-contiguous fc_t))
           (qc (tensor-contiguous q_t))
           (ic (tensor-contiguous init_st))
           (go (tensor-contiguous grad_out))
           (n  (tensor-numel xc))
           (gx  (tensor-zeros-like xc))
           (gfc (tensor-zeros-like fc))
           (gq  (tensor-zeros-like qc))
           (gi  (tensor-zeros-like ic)))
      (c-inline "{
        constexpr float PI = 3.14159265358979323846f;
        const int64_t N = v_n;
        const float* px = v_xc.data_ptr<float>();
        const float* pfc = v_fc.data_ptr<float>();
        const float* pq = v_qc.data_ptr<float>();
        const int64_t nfc = v_fc.numel(), nq = v_qc.numel();
        const float* glp = v_go.data_ptr<float>();
        const float* gbp = glp + N;
        const float* ghp = glp + 2 * N;
        float* gx = v_gx.data_ptr<float>();
        float* gfc = v_gfc.data_ptr<float>();
        float* gq = v_gq.data_ptr<float>();
        float* gi = v_gi.data_ptr<float>();
        const float sr = v_sr;
        const float max_fc = 0.44f * sr;

        std::vector<float> ic1_h(N), ic2_h(N), v1_h(N), v3_h(N), g_h(N), k_h(N), a1_h(N), a2_h(N), a3_h(N);
        float ic1 = v_ic.data_ptr<float>()[0];
        float ic2 = v_ic.data_ptr<float>()[1];
        for (int64_t t = 0; t < N; ++t) {
          ic1_h[t] = ic1; ic2_h[t] = ic2;
          float f = std::clamp(pfc[nfc == 1 ? 0 : t], 15.0f, max_fc);
          float q = std::clamp(pq[nq == 1 ? 0 : t], 0.5f, 20.0f);
          float k = 1.0f / q;
          float g = std::tan(PI * f / sr);
          float a1 = 1.0f / (1.0f + g * (g + k));
          float a2 = g * a1;
          float a3 = g * a2;
          float v3 = px[t] - ic2;
          float v1 = a1 * ic1 + a2 * v3;
          float v2 = ic2 + a2 * ic1 + a3 * v3;
          v1_h[t] = v1; v3_h[t] = v3;
          g_h[t] = g; k_h[t] = k; a1_h[t] = a1; a2_h[t] = a2; a3_h[t] = a3;
          ic1 = 2.0f * v1 - ic1;
          ic2 = 2.0f * v2 - ic2;
        }
        float a_ic1 = 0.0f, a_ic2 = 0.0f;
        for (int64_t t = N - 1; t >= 0; --t) {
          float g = g_h[t], k = k_h[t], a1 = a1_h[t], a2 = a2_h[t], a3 = a3_h[t];
          float ic1_p = ic1_h[t], v1 = v1_h[t], v3 = v3_h[t];
          float d_lp = glp[t], d_bp = gbp[t], d_hp = ghp[t];

          float d_x = d_hp;
          float d_k = -d_hp * v1;
          float d_v1 = d_bp - d_hp * k + 2.0f * a_ic1;
          float d_v2 = d_lp - d_hp + 2.0f * a_ic2;
          float n_ic1 = -a_ic1;
          float n_ic2 = -a_ic2;

          n_ic2 += d_v2;
          n_ic1 += d_v2 * a2;
          float d_a2 = d_v2 * ic1_p;
          float d_a3 = d_v2 * v3;
          float d_v3 = d_v2 * a3;

          n_ic1 += d_v1 * a1;
          float d_a1 = d_v1 * ic1_p;
          d_a2 += d_v1 * v3;
          d_v3 += d_v1 * a2;

          d_x += d_v3;
          n_ic2 -= d_v3;
          gx[t] = d_x;

          float d_g = d_a3 * a2;
          d_a2 += d_a3 * g;
          d_g  += d_a2 * a1;
          d_a1 += d_a2 * g;
          float d_D = -d_a1 * a1 * a1;
          d_g  += d_D * (2.0f * g + k);
          d_k  += d_D * g;

          int64_t ifc = (nfc == 1) ? 0 : t;
          float raw_f = pfc[ifc];
          if (raw_f > 15.0f && raw_f < max_fc) {
            gfc[ifc] += d_g * (1.0f + g * g) * (PI / sr);
          }
          int64_t iq = (nq == 1) ? 0 : t;
          float raw_q = pq[iq];
          if (raw_q > 0.5f && raw_q < 20.0f) {
            gq[iq] += d_k * (-1.0f / (raw_q * raw_q));
          }
          a_ic1 = n_ic1;
          a_ic2 = n_ic2;
        }
        gi[0] = a_ic1;
        gi[1] = a_ic2;
      }")
      (grads gx gfc gq gi))))

;; ==================== 3. Differentiable 24 dB/oct 4-Pole Moog Ladder Filter ====================

(define-native-autograd (diff-ladder (x tensor) (fc_t tensor) (res_t tensor)
                                     (drive_t tensor) (init_st tensor) (sr float32) -> tensor)
  "Differentiable 24 dB/oct 2x-oversampled nonlinear 4-pole Moog transistor ladder filter."
  (save x fc_t res_t drive_t init_st)
  (forward
    (let* ((xc (tensor-contiguous x))
           (fc (tensor-contiguous fc_t))
           (rc (tensor-contiguous res_t))
           (dc (tensor-contiguous drive_t))
           (ic (tensor-contiguous init_st))
           (n  (tensor-numel xc))
           (out (tensor-zeros-f32 n)))
      (c-inline "{
        constexpr float PI = 3.14159265358979323846f;
        const int64_t N = v_n;
        const float* px = v_xc.data_ptr<float>();
        const float* pfc = v_fc.data_ptr<float>();
        const float* pr = v_rc.data_ptr<float>();
        const float* pd = v_dc.data_ptr<float>();
        float* po = v_out.data_ptr<float>();
        const int64_t nfc = v_fc.numel(), nr = v_rc.numel(), nd = v_dc.numel();
        const float sr = v_sr;
        const float max_fc = 0.42f * sr;
        float s0 = v_ic.data_ptr<float>()[0];
        float s1 = v_ic.data_ptr<float>()[1];
        float s2 = v_ic.data_ptr<float>()[2];
        float s3 = v_ic.data_ptr<float>()[3];
        for (int64_t t = 0; t < N; ++t) {
          float f  = std::clamp(pfc[nfc == 1 ? 0 : t], 20.0f, max_fc);
          float r  = std::clamp(pr[nr == 1 ? 0 : t], 0.0f, 0.98f);
          float dr = std::clamp(pd[nd == 1 ? 0 : t], 0.2f, 8.0f);
          float a  = 1.0f - std::exp(-PI * f / sr); // 2x oversampled pole
          float k  = r * 3.92f;
          float xv = px[t];
          for (int os = 0; os < 2; ++os) {
            float u = std::tanh(dr * xv - k * s3);
            s0 = s0 + a * (u - std::tanh(s0));
            s1 = s1 + a * (std::tanh(s0) - std::tanh(s1));
            s2 = s2 + a * (std::tanh(s1) - std::tanh(s2));
            s3 = s3 + a * (std::tanh(s2) - std::tanh(s3));
          }
          po[t] = s3;
        }
      }")
      out))
  (backward (grad_out)
    (let* ((xc (tensor-contiguous x))
           (fc (tensor-contiguous fc_t))
           (rc (tensor-contiguous res_t))
           (dc (tensor-contiguous drive_t))
           (ic (tensor-contiguous init_st))
           (go (tensor-contiguous grad_out))
           (n  (tensor-numel xc))
           (gx  (tensor-zeros-like xc))
           (gfc (tensor-zeros-like fc))
           (gr  (tensor-zeros-like rc))
           (gd  (tensor-zeros-like dc))
           (gi  (tensor-zeros-like ic)))
      (c-inline "{
        constexpr float PI = 3.14159265358979323846f;
        const int64_t N = v_n;
        const float* px = v_xc.data_ptr<float>();
        const float* pfc = v_fc.data_ptr<float>();
        const float* pr = v_rc.data_ptr<float>();
        const float* pd = v_dc.data_ptr<float>();
        const float* pg = v_go.data_ptr<float>();
        float* gx = v_gx.data_ptr<float>();
        float* gfc = v_gfc.data_ptr<float>();
        float* gr = v_gr.data_ptr<float>();
        float* gd = v_gd.data_ptr<float>();
        float* gi = v_gi.data_ptr<float>();
        const int64_t nfc = v_fc.numel(), nr = v_rc.numel(), nd = v_dc.numel();
        const float sr = v_sr;
        const float max_fc = 0.42f * sr;

        // Record forward states for all 2*N substeps
        std::vector<float> st(static_cast<size_t>(2 * N * 5)); // s0_pre, s1_pre, s2_pre, s3_pre, u
        std::vector<float> st_post(static_cast<size_t>(2 * N * 4));
        float s0 = v_ic.data_ptr<float>()[0];
        float s1 = v_ic.data_ptr<float>()[1];
        float s2 = v_ic.data_ptr<float>()[2];
        float s3 = v_ic.data_ptr<float>()[3];
        for (int64_t t = 0; t < N; ++t) {
          float f  = std::clamp(pfc[nfc == 1 ? 0 : t], 20.0f, max_fc);
          float r  = std::clamp(pr[nr == 1 ? 0 : t], 0.0f, 0.98f);
          float dr = std::clamp(pd[nd == 1 ? 0 : t], 0.2f, 8.0f);
          float a  = 1.0f - std::exp(-PI * f / sr);
          float k  = r * 3.92f;
          float xv = px[t];
          for (int os = 0; os < 2; ++os) {
            size_t idx = static_cast<size_t>(2 * t + os);
            float u = std::tanh(dr * xv - k * s3);
            st[idx * 5 + 0] = s0; st[idx * 5 + 1] = s1;
            st[idx * 5 + 2] = s2; st[idx * 5 + 3] = s3;
            st[idx * 5 + 4] = u;
            s0 = s0 + a * (u - std::tanh(s0));
            s1 = s1 + a * (std::tanh(s0) - std::tanh(s1));
            s2 = s2 + a * (std::tanh(s1) - std::tanh(s2));
            s3 = s3 + a * (std::tanh(s2) - std::tanh(s3));
            st_post[idx * 4 + 0] = s0; st_post[idx * 4 + 1] = s1;
            st_post[idx * 4 + 2] = s2; st_post[idx * 4 + 3] = s3;
          }
        }

        float as0 = 0.0f, as1 = 0.0f, as2 = 0.0f, as3 = 0.0f;
        for (int64_t t = N - 1; t >= 0; --t) {
          as3 += pg[t];
          int64_t ifc = (nfc == 1) ? 0 : t;
          int64_t ir  = (nr  == 1) ? 0 : t;
          int64_t id  = (nd  == 1) ? 0 : t;
          float raw_f = pfc[ifc], raw_r = pr[ir], raw_d = pd[id];
          float f  = std::clamp(raw_f, 20.0f, max_fc);
          float r  = std::clamp(raw_r, 0.0f, 0.98f);
          float dr = std::clamp(raw_d, 0.2f, 8.0f);
          float a  = 1.0f - std::exp(-PI * f / sr);
          float k  = r * 3.92f;
          float xv = px[t];
          float d_a_tot = 0.0f, d_k_tot = 0.0f, d_dr_tot = 0.0f, d_x_tot = 0.0f;

          for (int os = 1; os >= 0; --os) {
            size_t idx = static_cast<size_t>(2 * t + os);
            float p0 = st[idx * 5 + 0], p1 = st[idx * 5 + 1];
            float p2 = st[idx * 5 + 2], p3 = st[idx * 5 + 3], u = st[idx * 5 + 4];
            float n0 = st_post[idx * 4 + 0], n1 = st_post[idx * 4 + 1];
            float n2 = st_post[idx * 4 + 2];

            float tp0 = std::tanh(p0), tp1 = std::tanh(p1), tp2 = std::tanh(p2), tp3 = std::tanh(p3);
            float tn0 = std::tanh(n0), tn1 = std::tanh(n1), tn2 = std::tanh(n2);

            // Stage 3: n3 = p3 + a * (tanh(n2) - tanh(p3))
            d_a_tot += as3 * (tn2 - tp3);
            as2     += as3 * a * (1.0f - tn2 * tn2);
            float as3_pre = as3 * (1.0f - a * (1.0f - tp3 * tp3));

            // Stage 2: n2 = p2 + a * (tanh(n1) - tanh(p2))
            d_a_tot += as2 * (tn1 - tp2);
            as1     += as2 * a * (1.0f - tn1 * tn1);
            float as2_pre = as2 * (1.0f - a * (1.0f - tp2 * tp2));

            // Stage 1: n1 = p1 + a * (tanh(n0) - tanh(p1))
            d_a_tot += as1 * (tn0 - tp1);
            as0     += as1 * a * (1.0f - tn0 * tn0);
            float as1_pre = as1 * (1.0f - a * (1.0f - tp1 * tp1));

            // Stage 0: n0 = p0 + a * (u - tanh(p0))
            d_a_tot += as0 * (u - tp0);
            float d_u = as0 * a;
            float as0_pre = as0 * (1.0f - a * (1.0f - tp0 * tp0));

            // Feedback input: u = tanh(dr * xv - k * p3)
            float d_arg = d_u * (1.0f - u * u);
            d_dr_tot += d_arg * xv;
            d_x_tot  += d_arg * dr;
            d_k_tot  -= d_arg * p3;
            as3_pre  -= d_arg * k;

            as0 = as0_pre; as1 = as1_pre; as2 = as2_pre; as3 = as3_pre;
          }
          gx[t] = d_x_tot;
          if (raw_f > 20.0f && raw_f < max_fc) {
            gfc[ifc] += d_a_tot * (1.0f - a) * (PI / sr);
          }
          if (raw_r > 0.0f && raw_r < 0.98f) {
            gr[ir] += d_k_tot * 3.92f;
          }
          if (raw_d > 0.2f && raw_d < 8.0f) {
            gd[id] += d_dr_tot;
          }
        }
        gi[0] = as0; gi[1] = as1; gi[2] = as2; gi[3] = as3;
      }")
      (grads gx gfc gr gd gi))))

;; ==================== 4. Differentiable Exponential ADSR Envelope ====================

(define-native-autograd (diff-adsr (gate_t tensor) (atk_t tensor) (dec_t tensor)
                                   (sus_t tensor) (rel_t tensor) (init_st tensor)
                                   (sr float32) -> tensor)
  "Differentiable analog exponential ADSR envelope generator with exact BPTT gradients."
  (save gate_t atk_t dec_t sus_t rel_t init_st)
  (forward
    (let* ((gc (tensor-contiguous gate_t))
           (ac (tensor-contiguous atk_t))
           (dc (tensor-contiguous dec_t))
           (sc (tensor-contiguous sus_t))
           (rc (tensor-contiguous rel_t))
           (ic (tensor-contiguous init_st))
           (n  (tensor-numel gc))
           (out (tensor-zeros-f32 n)))
      (c-inline "{
        const int64_t N = v_n;
        const float* pg = v_gc.data_ptr<float>();
        const float* pa = v_ac.data_ptr<float>();
        const float* pd = v_dc.data_ptr<float>();
        const float* ps = v_sc.data_ptr<float>();
        const float* pr = v_rc.data_ptr<float>();
        float* po = v_out.data_ptr<float>();
        const int64_t na = v_ac.numel(), nd = v_dc.numel(), ns = v_sc.numel(), nr = v_rc.numel();
        const float sr = v_sr;
        float env = v_ic.data_ptr<float>()[0];
        int stage = static_cast<int>(std::lround(v_ic.data_ptr<float>()[1])); // 0=Rel, 1=Atk, 2=Dec/Sus
        bool prev_g = (stage > 0);
        for (int64_t t = 0; t < N; ++t) {
          bool g_on = (pg[t] >= 0.5f);
          if (g_on && !prev_g) stage = 1;
          else if (!g_on) stage = 0;
          prev_g = g_on;

          if (stage == 1) {
            float tau = std::max(pa[na == 1 ? 0 : t], 1e-4f) * 0.35f;
            float c = 1.0f - std::exp(-1.0f / (tau * sr));
            env = env + c * (1.22f - env);
            if (env >= 1.0f) { env = 1.0f; stage = 2; }
          } else if (stage == 2) {
            float tau = std::max(pd[nd == 1 ? 0 : t], 1e-4f) * 0.35f;
            float c = 1.0f - std::exp(-1.0f / (tau * sr));
            float sus = std::clamp(ps[ns == 1 ? 0 : t], 0.0f, 1.0f);
            env = env + c * (sus - env);
          } else {
            float tau = std::max(pr[nr == 1 ? 0 : t], 1e-4f) * 0.35f;
            float c = 1.0f - std::exp(-1.0f / (tau * sr));
            env = env + c * (0.0f - env);
          }
          po[t] = env;
        }
      }")
      out))
  (backward (grad_out)
    (let* ((gc (tensor-contiguous gate_t))
           (ac (tensor-contiguous atk_t))
           (dc (tensor-contiguous dec_t))
           (sc (tensor-contiguous sus_t))
           (rc (tensor-contiguous rel_t))
           (ic (tensor-contiguous init_st))
           (go (tensor-contiguous grad_out))
           (n  (tensor-numel gc))
           (gg (tensor-zeros-like gc))
           (ga (tensor-zeros-like ac))
           (gd (tensor-zeros-like dc))
           (gs (tensor-zeros-like sc))
           (gr (tensor-zeros-like rc))
           (gi (tensor-zeros-like ic)))
      (c-inline "{
        const int64_t N = v_n;
        const float* pg = v_gc.data_ptr<float>();
        const float* pa = v_ac.data_ptr<float>();
        const float* pd = v_dc.data_ptr<float>();
        const float* ps = v_sc.data_ptr<float>();
        const float* pr = v_rc.data_ptr<float>();
        const float* pgo = v_go.data_ptr<float>();
        float* ga = v_ga.data_ptr<float>();
        float* gd = v_gd.data_ptr<float>();
        float* gs = v_gs.data_ptr<float>();
        float* gr = v_gr.data_ptr<float>();
        float* gi = v_gi.data_ptr<float>();
        const int64_t na = v_ac.numel(), nd = v_dc.numel(), ns = v_sc.numel(), nr = v_rc.numel();
        const float sr = v_sr;

        std::vector<float> e_prev(N), c_arr(N), tau_arr(N), tgt_arr(N);
        std::vector<uint8_t> st_arr(N), clamped_arr(N);
        float env = v_ic.data_ptr<float>()[0];
        int stage = static_cast<int>(std::lround(v_ic.data_ptr<float>()[1]));
        bool prev_g = (stage > 0);
        for (int64_t t = 0; t < N; ++t) {
          e_prev[t] = env;
          bool g_on = (pg[t] >= 0.5f);
          if (g_on && !prev_g) stage = 1;
          else if (!g_on) stage = 0;
          prev_g = g_on;

          st_arr[t] = static_cast<uint8_t>(stage);
          clamped_arr[t] = 0;
          if (stage == 1) {
            float tau = std::max(pa[na == 1 ? 0 : t], 1e-4f) * 0.35f;
            float c = 1.0f - std::exp(-1.0f / (tau * sr));
            tau_arr[t] = tau; c_arr[t] = c; tgt_arr[t] = 1.22f;
            env = env + c * (1.22f - env);
            if (env >= 1.0f) { env = 1.0f; stage = 2; clamped_arr[t] = 1; }
          } else if (stage == 2) {
            float tau = std::max(pd[nd == 1 ? 0 : t], 1e-4f) * 0.35f;
            float c = 1.0f - std::exp(-1.0f / (tau * sr));
            float sus = std::clamp(ps[ns == 1 ? 0 : t], 0.0f, 1.0f);
            tau_arr[t] = tau; c_arr[t] = c; tgt_arr[t] = sus;
            env = env + c * (sus - env);
          } else {
            float tau = std::max(pr[nr == 1 ? 0 : t], 1e-4f) * 0.35f;
            float c = 1.0f - std::exp(-1.0f / (tau * sr));
            tau_arr[t] = tau; c_arr[t] = c; tgt_arr[t] = 0.0f;
            env = env + c * (0.0f - env);
          }
        }
        float adj = 0.0f;
        for (int64_t t = N - 1; t >= 0; --t) {
          adj += pgo[t];
          if (clamped_arr[t]) { adj = 0.0f; continue; }
          float c = c_arr[t], tau = tau_arr[t];
          float dc = adj * (tgt_arr[t] - e_prev[t]);
          float dc_dparam = -(1.0f - c) * 0.35f / (tau * tau * sr);
          uint8_t s = st_arr[t];
          if (s == 1) {
            int64_t ia = (na == 1) ? 0 : t;
            if (pa[ia] > 1e-4f) ga[ia] += dc * dc_dparam;
          } else if (s == 2) {
            int64_t id = (nd == 1) ? 0 : t;
            int64_t is = (ns == 1) ? 0 : t;
            if (pd[id] > 1e-4f) gd[id] += dc * dc_dparam;
            if (ps[is] > 0.0f && ps[is] < 1.0f) gs[is] += adj * c;
          } else {
            int64_t ir = (nr == 1) ? 0 : t;
            if (pr[ir] > 1e-4f) gr[ir] += dc * dc_dparam;
          }
          adj = adj * (1.0f - c);
        }
        gi[0] = adj;
      }")
      (grads gg ga gd gs gr gi))))

;; ==================== 5. Differentiable Modulated Fractional Feedback Delay ====================

(define-native-autograd (diff-delay (x tensor) (delay_samp_t tensor) (fb_t tensor)
                                    (init_buf tensor) -> tensor)
  "Differentiable linearly-interpolated fractional feedback delay line with exact BPTT."
  (save x delay_samp_t fb_t init_buf)
  (forward
    (let* ((xc (tensor-contiguous x))
           (dc (tensor-contiguous delay_samp_t))
           (fc (tensor-contiguous fb_t))
           (bc (tensor-contiguous init_buf))
           (n  (tensor-numel xc))
           (out (tensor-zeros-f32 n)))
      (c-inline "{
        const int64_t N = v_n;
        const int64_t L = v_bc.numel();
        const float* px = v_xc.data_ptr<float>();
        const float* pd = v_dc.data_ptr<float>();
        const float* pf = v_fc.data_ptr<float>();
        float* po = v_out.data_ptr<float>();
        const int64_t nd = v_dc.numel(), nf = v_fc.numel();

        std::vector<float> buf(v_bc.data_ptr<float>(), v_bc.data_ptr<float>() + L);
        const float max_d = static_cast<float>(L - 2);
        int64_t w = 0;
        for (int64_t t = 0; t < N; ++t) {
          float d  = std::clamp(pd[nd == 1 ? 0 : t], 1.0f, max_d);
          float fb = std::clamp(pf[nf == 1 ? 0 : t], -0.995f, 0.995f);
          int64_t d0 = static_cast<int64_t>(std::floor(d));
          float frac = d - static_cast<float>(d0);
          int64_t r0 = (w - d0 + L) % L;
          int64_t r1 = (w - d0 - 1 + L) % L;
          float y = (1.0f - frac) * buf[r0] + frac * buf[r1];
          po[t] = y;
          buf[w] = px[t] + fb * y;
          w = (w + 1) % L;
        }
      }")
      out))
  (backward (grad_out)
    (let* ((xc (tensor-contiguous x))
           (dc (tensor-contiguous delay_samp_t))
           (fc (tensor-contiguous fb_t))
           (bc (tensor-contiguous init_buf))
           (go (tensor-contiguous grad_out))
           (n  (tensor-numel xc))
           (gx (tensor-zeros-like xc))
           (gd (tensor-zeros-like dc))
           (gf (tensor-zeros-like fc))
           (gb (tensor-zeros-like bc)))
      (c-inline "{
        const int64_t N = v_n;
        const int64_t L = v_bc.numel();
        const float* px = v_xc.data_ptr<float>();
        const float* pd = v_dc.data_ptr<float>();
        const float* pf = v_fc.data_ptr<float>();
        const float* pg = v_go.data_ptr<float>();
        float* gx = v_gx.data_ptr<float>();
        float* gd = v_gd.data_ptr<float>();
        float* gf = v_gf.data_ptr<float>();
        float* gb = v_gb.data_ptr<float>();
        const int64_t nd = v_dc.numel(), nf = v_fc.numel();

        std::vector<float> buf(v_bc.data_ptr<float>(), v_bc.data_ptr<float>() + L);
        std::vector<float> y_h(N), b0_h(N), b1_h(N), frac_h(N);
        std::vector<int64_t> r0_h(N), r1_h(N), w_h(N);
        const float max_d = static_cast<float>(L - 2);
        int64_t w = 0;
        for (int64_t t = 0; t < N; ++t) {
          float d  = std::clamp(pd[nd == 1 ? 0 : t], 1.0f, max_d);
          float fb = std::clamp(pf[nf == 1 ? 0 : t], -0.995f, 0.995f);
          int64_t d0 = static_cast<int64_t>(std::floor(d));
          float frac = d - static_cast<float>(d0);
          int64_t r0 = (w - d0 + L) % L;
          int64_t r1 = (w - d0 - 1 + L) % L;
          float b0 = buf[r0], b1 = buf[r1];
          float y = (1.0f - frac) * b0 + frac * b1;
          y_h[t] = y; b0_h[t] = b0; b1_h[t] = b1; frac_h[t] = frac;
          r0_h[t] = r0; r1_h[t] = r1; w_h[t] = w;
          buf[w] = px[t] + fb * y;
          w = (w + 1) % L;
        }

        std::vector<float> gbuf(L, 0.0f);
        for (int64_t t = N - 1; t >= 0; --t) {
          int64_t wt = w_h[t], r0 = r0_h[t], r1 = r1_h[t];
          int64_t id = (nd == 1) ? 0 : t;
          int64_t ifb = (nf == 1) ? 0 : t;
          float raw_d = pd[id], raw_fb = pf[ifb];
          float fb = std::clamp(raw_fb, -0.995f, 0.995f);
          float gw = gbuf[wt];
          gbuf[wt] = 0.0f;

          gx[t] = gw;
          if (raw_fb > -0.995f && raw_fb < 0.995f) gf[ifb] += gw * y_h[t];
          float gy = pg[t] + gw * fb;
          if (raw_d > 1.0f && raw_d < max_d) gd[id] += gy * (b1_h[t] - b0_h[t]);
          gbuf[r0] += gy * (1.0f - frac_h[t]);
          gbuf[r1] += gy * frac_h[t];
        }
        for (int64_t i = 0; i < L; ++i) gb[i] = gbuf[i];
      }")
      (grads gx gd gf gb))))

;; ==================== 6. Differentiable Sample-and-Hold ====================
;; On rising edge of trig_t (trig >= 0.5 and prev < 0.5), latches x[t] and holds it;
;; gradients flow cleanly from every held sample back to the latched input sample x[t_latch]!

(define-native-autograd (diff-sh (x tensor) (trig_t tensor) (init_val tensor) -> tensor)
  "Differentiable Sample-and-Hold: latches x[t] on rising edge of trig_t, backpropagating gradients from all held samples to the latched sample."
  (save x trig_t init_val)
  (forward
    (let* ((xc (tensor-contiguous x))
           (tc (tensor-contiguous trig_t))
           (ic (tensor-contiguous init_val))
           (n  (tensor-numel xc))
           (out (tensor-zeros-f32 n)))
      (c-inline "{
        const int64_t N = v_n;
        const float* px = v_xc.data_ptr<float>();
        const float* pt = v_tc.data_ptr<float>();
        float* po = v_out.data_ptr<float>();
        float held = v_ic.data_ptr<float>()[0];
        bool prev_hi = (v_ic.data_ptr<float>()[1] >= 0.5f);
        for (int64_t t = 0; t < N; ++t) {
          bool hi = (pt[t] >= 0.5f);
          if (hi && !prev_hi) held = px[t];
          prev_hi = hi;
          po[t] = held;
        }
      }")
      out))
  (backward (grad_out)
    (let* ((xc (tensor-contiguous x))
           (tc (tensor-contiguous trig_t))
           (ic (tensor-contiguous init_val))
           (go (tensor-contiguous grad_out))
           (n  (tensor-numel xc))
           (gx (tensor-zeros-like xc))
           (gt (tensor-zeros-like tc))
           (gi (tensor-zeros-like ic)))
      (c-inline "{
        const int64_t N = v_n;
        const float* pt = v_tc.data_ptr<float>();
        const float* pg = v_go.data_ptr<float>();
        float* gx = v_gx.data_ptr<float>();
        float* gi = v_gi.data_ptr<float>();
        bool prev_hi = (v_ic.data_ptr<float>()[1] >= 0.5f);
        int64_t src_idx = -1;
        for (int64_t t = 0; t < N; ++t) {
          bool hi = (pt[t] >= 0.5f);
          if (hi && !prev_hi) src_idx = t;
          prev_hi = hi;
          if (src_idx >= 0) gx[src_idx] += pg[t];
          else gi[0] += pg[t];
        }
      }")
      (grads gx gt gi))))
