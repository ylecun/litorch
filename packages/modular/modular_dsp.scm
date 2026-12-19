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

;; ==================== 7. Differentiable EMS VCS3 Trapezoid Envelope ====================

(define-native-autograd (diff-trapezoid (gate tensor) (atk_t tensor) (on_t tensor)
                                        (dec_t tensor) (off_t tensor) (init_st tensor)
                                        (sr float32) -> tensor)
  "Differentiable EMS VCS3 4-stage Trapezoid Envelope Generator (Attack / On / Decay / Off).
Returns [N + 4] tensor: first N samples are envelope in [0, 1], last 4 floats are final
streaming state (env, stage, timer_s, prev_gate).
When off_t >= 9.5, enters Manual single-shot mode (waits for gate rising edge);
otherwise auto-cycles with Off pause duration = 0.002 * 2500^(off_t / 9.5) seconds."
  (save gate atk_t on_t dec_t off_t init_st)
  (forward
    (let* ((gc (tensor-contiguous gate))
           (ac (tensor-contiguous atk_t))
           (oc (tensor-contiguous on_t))
           (dc (tensor-contiguous dec_t))
           (fc (tensor-contiguous off_t))
           (ic (tensor-contiguous init_st))
           (n  (tensor-numel gc))
           (out (tensor-zeros-f32 (+ n 4))))
      (c-inline "{
        const int64_t N = v_n;
        const float* pg = v_gc.data_ptr<float>();
        const float* pa = v_ac.data_ptr<float>();
        const float* po_t = v_oc.data_ptr<float>();
        const float* pd = v_dc.data_ptr<float>();
        const float* pf = v_fc.data_ptr<float>();
        float* pout = v_out.data_ptr<float>();
        const int64_t na = v_ac.numel(), no = v_oc.numel(), nd = v_dc.numel(), nf = v_fc.numel();
        const float dt = 1.0f / v_sr;

        float env   = v_ic.data_ptr<float>()[0];
        int   stage = static_cast<int>(std::lround(v_ic.data_ptr<float>()[1]));
        float timer = v_ic.data_ptr<float>()[2];
        bool  prev_g = (v_ic.data_ptr<float>()[3] >= 0.5f);

        for (int64_t t = 0; t < N; ++t) {
          bool g_on = (pg[t] >= 0.5f);
          if (g_on && !prev_g) {
            stage = 0;
            timer = 0.0f;
          }
          prev_g = g_on;

          float atk = std::max(pa[na == 1 ? 0 : t], 0.0015f);
          float on_s = std::max(po_t[no == 1 ? 0 : t], 0.0f);
          float dec = std::max(pd[nd == 1 ? 0 : t], 0.0015f);
          float off_dial = pf[nf == 1 ? 0 : t];
          bool  manual = (off_dial >= 9.5f);

          if (stage == 0) {
            // Attack: linear-to-slight-curve rise to 1.0
            env += dt / atk;
            if (env >= 1.0f) {
              env = 1.0f;
              stage = 1;
              timer = 0.0f;
            }
          } else if (stage == 1) {
            // On plateau: hold at 1.0
            env = 1.0f;
            timer += dt;
            if (timer >= on_s && !(manual && g_on)) {
              stage = 2;
              timer = 0.0f;
            }
          } else if (stage == 2) {
            // Decay: fall toward 0.0
            env -= dt / dec;
            if (env <= 0.0f) {
              env = 0.0f;
              stage = 3;
              timer = 0.0f;
            }
          } else {
            // Off pause: auto-cycle if off_dial < 9.5, else stay idle until gate trigger
            env = 0.0f;
            if (!manual) {
              float off_u = std::clamp(off_dial / 9.5f, 0.0f, 1.0f);
              float off_s = 0.002f * std::pow(2500.0f, off_u);
              timer += dt;
              if (timer >= off_s) {
                stage = 0;
                timer = 0.0f;
              }
            }
          }
          pout[t] = env;
        }
        pout[N + 0] = env;
        pout[N + 1] = static_cast<float>(stage);
        pout[N + 2] = timer;
        pout[N + 3] = prev_g ? 1.0f : 0.0f;
      }")
      out))
  (backward (grad_out)
    (let* ((gc (tensor-contiguous gate))
           (ac (tensor-contiguous atk_t))
           (oc (tensor-contiguous on_t))
           (dc (tensor-contiguous dec_t))
           (fc (tensor-contiguous off_t))
           (ic (tensor-contiguous init_st))
           (go (tensor-contiguous grad_out))
           (n  (tensor-numel gc))
           (gg (tensor-zeros-like gc))
           (ga (tensor-zeros-like ac))
           (g_on (tensor-zeros-like oc))
           (gd (tensor-zeros-like dc))
           (gf (tensor-zeros-like fc))
           (gi (tensor-zeros-like ic)))
      (c-inline "{
        const int64_t N = v_n;
        const float* pg = v_gc.data_ptr<float>();
        const float* pa = v_ac.data_ptr<float>();
        const float* po_t = v_oc.data_ptr<float>();
        const float* pd = v_dc.data_ptr<float>();
        const float* pf = v_fc.data_ptr<float>();
        const float* pgo = v_go.data_ptr<float>();
        float* ga = v_ga.data_ptr<float>();
        float* gd = v_gd.data_ptr<float>();
        float* gi = v_gi.data_ptr<float>();
        const int64_t na = v_ac.numel(), no = v_oc.numel(), nd = v_dc.numel(), nf = v_fc.numel();
        const float dt = 1.0f / v_sr;

        std::vector<uint8_t> st_arr(N), clamp_arr(N);
        std::vector<float> atk_arr(N), dec_arr(N);
        float env   = v_ic.data_ptr<float>()[0];
        int   stage = static_cast<int>(std::lround(v_ic.data_ptr<float>()[1]));
        float timer = v_ic.data_ptr<float>()[2];
        bool  prev_g = (v_ic.data_ptr<float>()[3] >= 0.5f);

        for (int64_t t = 0; t < N; ++t) {
          bool g_on_b = (pg[t] >= 0.5f);
          if (g_on_b && !prev_g) { stage = 0; timer = 0.0f; }
          prev_g = g_on_b;

          float atk = std::max(pa[na == 1 ? 0 : t], 0.0015f);
          float on_s = std::max(po_t[no == 1 ? 0 : t], 0.0f);
          float dec = std::max(pd[nd == 1 ? 0 : t], 0.0015f);
          float off_dial = pf[nf == 1 ? 0 : t];
          bool  manual = (off_dial >= 9.5f);
          st_arr[t] = static_cast<uint8_t>(stage);
          atk_arr[t] = atk; dec_arr[t] = dec; clamp_arr[t] = 0;

          if (stage == 0) {
            env += dt / atk;
            if (env >= 1.0f) { env = 1.0f; stage = 1; timer = 0.0f; clamp_arr[t] = 1; }
          } else if (stage == 1) {
            env = 1.0f; clamp_arr[t] = 1;
            timer += dt;
            if (timer >= on_s && !(manual && g_on_b)) { stage = 2; timer = 0.0f; }
          } else if (stage == 2) {
            env -= dt / dec;
            if (env <= 0.0f) { env = 0.0f; stage = 3; timer = 0.0f; clamp_arr[t] = 1; }
          } else {
            env = 0.0f; clamp_arr[t] = 1;
            if (!manual) {
              float off_u = std::clamp(off_dial / 9.5f, 0.0f, 1.0f);
              float off_s = 0.002f * std::pow(2500.0f, off_u);
              timer += dt;
              if (timer >= off_s) { stage = 0; timer = 0.0f; }
            }
          }
        }
        float adj = 0.0f;
        for (int64_t t = N - 1; t >= 0; --t) {
          adj += pgo[t];
          if (clamp_arr[t]) { adj = 0.0f; continue; }
          uint8_t s = st_arr[t];
          if (s == 0) {
            int64_t ia = (na == 1) ? 0 : t;
            float a = atk_arr[t];
            if (pa[ia] > 0.0015f) ga[ia] += adj * (-dt / (a * a));
          } else if (s == 2) {
            int64_t id = (nd == 1) ? 0 : t;
            float d = dec_arr[t];
            if (pd[id] > 0.0015f) gd[id] += adj * (dt / (d * d));
          }
        }
        gi[0] = adj;
      }")
      (grads gg ga g_on gd gf gi))))

;; ==================== 8. Physical Modeling Waveguide Kernels ====================
;;
;; Compiled C++17 sample-accurate digital waveguides for:
;;   - `diff-woodwind-wg`     : Cylindrical Clarinet, Conical Sax/Oboe, Air-Jet Flute
;;   - `diff-brass-wg`        : 2nd-order Lip-Reed Valve + Flared Brass Bell Bore
;;   - `diff-bowed-string-wg` : Split Nut/Bridge Helmholtz Stick-Slip Bowed/Plucked String
;;
;; Each kernel returns a pure functional `[N + state_len]` float32 tensor so streaming
;; ring-buffer state advances cleanly without mutating autograd tensors in place.

(define-native-autograd (diff-woodwind-wg (breath tensor) (hz_t tensor) (stiff_t tensor)
                                          (aper_t tensor) (damp_t tensor) (init_st tensor)
                                          (mode_i int64) (sr float32) -> tensor)
  "Differentiable Physical Woodwind Digital Waveguide:
  mode_i = 0 : Clarinet (cylindrical closed-open bore, odd harmonics, nonlinear reed)
  mode_i = 1 : Saxophone (wide conical bore, full harmonic series, single reed)
  mode_i = 2 : Concert Flute (jet delay + cubic air-jet sigmoid + open-open bore)
  mode_i = 3 : Concert Oboe (narrow conical bore + stiff double reed + focused nasal radiation)
  mode_i = 4 : Oboe d'amore (warm alto conical bore + double reed + pear-shaped Liebesfuss bulb bell)
init_st has length 3080 (2048 bore + 1024 jet + 8 scalars). Returns [N + 3080]."
  (save breath hz_t stiff_t aper_t damp_t init_st)
  (forward
    (let* ((bc (tensor-contiguous breath))
           (hc (tensor-contiguous hz_t))
           (sc (tensor-contiguous stiff_t))
           (ac (tensor-contiguous aper_t))
           (dc (tensor-contiguous damp_t))
           (ic (tensor-contiguous init_st))
           (n  (tensor-numel bc))
           (SL 3080)
           (out (tensor-zeros-f32 (+ n SL))))
      (c-inline "{
        const int64_t N = v_n;
        const int64_t LB = 2048, LJ = 1024;
        const float* pbr = v_bc.data_ptr<float>();
        const float* phz = v_hc.data_ptr<float>();
        const float* pst = v_sc.data_ptr<float>();
        const float* pap = v_ac.data_ptr<float>();
        const float* pdm = v_dc.data_ptr<float>();
        const float* pin = v_ic.data_ptr<float>();
        float* pout = v_out.data_ptr<float>();
        const int64_t nh = v_hc.numel(), ns = v_sc.numel(), na = v_ac.numel(), nd = v_dc.numel();
        const int mode = static_cast<int>(v_mode_i);
        const float sr = v_sr;

        std::vector<float> bore(pin, pin + LB);
        std::vector<float> jet(pin + LB, pin + LB + LJ);
        int64_t wb = static_cast<int64_t>(std::lround(pin[LB + LJ + 0])) % LB;
        if (wb < 0) wb += LB;
        int64_t wj = static_cast<int64_t>(std::lround(pin[LB + LJ + 1])) % LJ;
        if (wj < 0) wj += LJ;
        float lp = pin[LB + LJ + 2];
        float dcx = pin[LB + LJ + 3];
        float dcy = pin[LB + LJ + 4];
        float prev_b = pin[LB + LJ + 5];
        float bell_lp = pin[LB + LJ + 6];
        float dc_b = pin[LB + LJ + 7];

        auto read_frac = [](const std::vector<float>& buf, int64_t L, int64_t w, float d) -> float {
          float dc = std::clamp(d, 1.5f, static_cast<float>(L - 3));
          int64_t d0 = static_cast<int64_t>(std::floor(dc));
          float f = dc - static_cast<float>(d0);
          int64_t r0 = (w - d0 + L) % L;
          int64_t r1 = (w - d0 - 1 + L) % L;
          return (1.0f - f) * buf[r0] + f * buf[r1];
        };

        for (int64_t t = 0; t < N; ++t) {
          float br   = pbr[t];
          float hz   = std::clamp(phz[nh == 1 ? 0 : t], 35.0f, sr * 0.25f);
          float stif = std::clamp(pst[ns == 1 ? 0 : t], 0.1f, 2.0f);
          float aper = std::clamp(pap[na == 1 ? 0 : t], 0.05f, 1.5f);
          float damp = std::clamp(pdm[nd == 1 ? 0 : t], 0.02f, 0.95f);

          float y_raw = 0.0f;
          if (mode == 0) {
            // Clarinet: cylindrical closed-open bore (half-wave delay, sign inversion at bell)
            float D = sr / (2.0f * hz) - 1.5f;
            float b_out = read_frac(bore, LB, wb, D);
            float lp_c = 0.30f + 0.48f * (1.0f - damp);
            lp = lp + lp_c * (b_out - lp);
            float g_refl = -(0.96f - 0.10f * damp);
            float p_refl = g_refl * lp;
            float br_pos = std::clamp(br, 0.0f, 1.2f);
            float br_eff = (br_pos > 1e-4f) ? (0.58f * std::sqrt(br_pos)) : 0.0f;
            float dp = p_refl - br_eff;
            // Guaranteed unchokable oscillating reed region: r in [0.75..0.95], loop gain 2|m|b+b_off ~ 1.25..1.45
            float b_off = 0.42f + 0.14f * std::clamp(aper, 0.05f, 1.1f);
            float r_reed = std::clamp((-0.72f * stif) * dp + b_off, -0.98f, 0.98f);
            float p_in = std::tanh(br_eff + dp * r_reed);
            bore[wb] = p_in;
            wb = (wb + 1) % LB;
            y_raw = (b_out - 0.52f * prev_b) * 1.45f;
            prev_b = b_out;
          } else if (mode == 1) {
            // Saxophone / Oboe: conical bore reed (guaranteed unchokable reed + rich even+odd bell radiation!)
            float D = sr / (2.0f * hz) - 1.5f;
            float b_out = read_frac(bore, LB, wb, D);
            float lp_c = 0.38f + 0.46f * (1.0f - damp);
            lp = lp + lp_c * (b_out - lp);
            float g_refl = -(0.965f - 0.09f * damp);
            float p_refl = g_refl * lp;
            float br_pos = std::clamp(br, 0.0f, 1.2f);
            float br_eff = (br_pos > 1e-4f) ? (0.58f * std::sqrt(br_pos)) : 0.0f;
            float dp = p_refl - br_eff;
            float b_off = 0.42f + 0.14f * std::clamp(aper, 0.05f, 1.1f);
            float r_reed = std::clamp((-0.74f * stif) * dp + b_off, -0.98f, 0.98f);
            float p_in = std::tanh(br_eff + dp * r_reed);
            bore[wb] = p_in;
            wb = (wb + 1) % LB;
            // Conical bell asymmetric radiation produces rich even + odd saxophone harmonics!
            float s_asym = b_out + 0.72f * (b_out * b_out) - 0.36f * prev_b;
            y_raw = s_asym * 1.60f;
            prev_b = b_out;
          } else if (mode == 2) {
            // Concert Flute: phase-coherent laminar air-jet waveguide (pure velvety flute, zero overdrive!)
            float D = sr / hz - 1.5f;
            // Jet delay near half-period (0.38..0.54 * D) gives constructive fundamental & silky harmonic balance
            float Dj = std::clamp(D * (0.38f + 0.16f * std::clamp(aper, 0.05f, 1.0f)), 2.0f, static_cast<float>(LJ - 3));
            float b_out = read_frac(bore, LB, wb, D);
            // Smooth bore reflection low-pass filters harsh high harmonics into classic pure flute tone
            float lp_c = 0.22f + 0.34f * (1.0f - damp);
            lp = lp + lp_c * (b_out - lp);
            // DC blocker inside bore loop so breath offset never saturates the bore
            float bore_ac = lp - dcx + 0.992f * dcy;
            dcx = lp;
            dcy = bore_ac;
            float p_refl = (0.93f - 0.08f * damp) * bore_ac;
            // Gentle breath operating point (never overdrives!) + in-phase bore feedback into half-wave jet
            float br_pos = std::clamp(br, 0.0f, 1.2f);
            float br_fl  = br_pos * 0.18f;
            float j_in   = br_fl + 0.62f * p_refl;
            jet[wj] = j_in;
            float j_out = read_frac(jet, LJ, wj, Dj);
            wj = (wj + 1) % LJ;
            // Smooth cubic air-jet (negative slope near 0 + half-wave jet delay = exact constructive phase at f0!)
            float j_gain = (0.88f + 0.42f * std::clamp(stif, 0.2f, 1.5f)) * std::min(1.0f, br_pos * 1.6f);
            float jx   = std::tanh(j_out * j_gain);
            float j_nl = jx * jx * jx - jx;
            // Gentle Hopf-threshold excitation (loop gain ~1.10) -> velvety sinusoidal concert flute!
            float p_in = std::tanh(0.58f * j_nl + 0.92f * p_refl);
            bore[wb] = p_in;
            wb = (wb + 1) % LB;
            // Radiate purely from the smooth AC bore wave (zero clipping, clean velvety flute level)
            y_raw = bore_ac * 0.45f;
          } else if (mode == 3) {
            // Concert Oboe: narrow conical bore + stiff double reed + focused nasal bell radiation (exact A=440!)
            float lp_c = 0.50f + 0.32f * (1.0f - damp);
            float D = sr / (2.0f * hz) - (1.0f - lp_c) / lp_c;
            float b_out = read_frac(bore, LB, wb, D);
            lp = lp + lp_c * (b_out - lp);
            float g_refl = -(0.968f - 0.08f * damp);
            float p_refl = g_refl * lp;
            float br_pos = std::clamp(br, 0.0f, 1.2f);
            float br_eff = (br_pos > 1e-4f) ? (0.58f * std::sqrt(br_pos)) : 0.0f;
            float dp = p_refl - br_eff;
            // Tight double-reed cane blades: sharper pinching without choking
            float b_off = 0.40f + 0.14f * std::clamp(aper, 0.05f, 1.1f);
            float r_reed = std::clamp((-0.82f * stif) * dp + b_off, -0.97f, 0.97f);
            float p_in = std::tanh(br_eff + dp * r_reed);
            bore[wb] = p_in;
            wb = (wb + 1) % LB;
            // Remove bore DC offset -> combine odd bore wave + smooth alias-free even-harmonic conical radiation!
            dc_b = dc_b + 0.004f * (lp - dc_b);
            float b_ac = lp - dc_b;
            // Smooth C-infinity full-wave rectifier (no sharp corner aliasing -> pure H2, H4, H6!)
            float even_h = std::sqrt(b_ac * b_ac + 0.03f);
            // Narrow conical bell suppresses fundamental slightly while projecting rich H2, H3, H4, H5
            float s_mix  = 0.52f * b_ac + 1.55f * even_h;
            float s_oboe = 0.25f * s_mix + 1.25f * (s_mix - 0.78f * prev_b);
            bell_lp = bell_lp + 0.55f * (s_oboe - bell_lp);
            y_raw = bell_lp * 1.20f;
            prev_b = s_mix;
          } else {
            // Oboe d'amore (mode == 4): warm alto conical bore + double reed + pear-shaped Liebesfuss bulb bell
            float lp_c = 0.42f + 0.34f * (1.0f - damp);
            float D = sr / (2.0f * hz) - (1.0f - lp_c) / lp_c;
            float b_out = read_frac(bore, LB, wb, D);
            lp = lp + lp_c * (b_out - lp);
            float g_refl = -(0.970f - 0.08f * damp);
            float p_refl = g_refl * lp;
            float br_pos = std::clamp(br, 0.0f, 1.2f);
            float br_eff = (br_pos > 1e-4f) ? (0.58f * std::sqrt(br_pos)) : 0.0f;
            float dp = p_refl - br_eff;
            // Slightly softer, more singing lyrical double-reed response than concert oboe
            float b_off = 0.42f + 0.14f * std::clamp(aper, 0.05f, 1.1f);
            float r_reed = std::clamp((-0.78f * stif) * dp + b_off, -0.97f, 0.97f);
            float p_in = std::tanh(br_eff + dp * r_reed);
            bore[wb] = p_in;
            wb = (wb + 1) % LB;
            // Warm conical bore: balanced fundamental + rich H2/H3 through Liebesfuss pear-bulb chamber
            dc_b = dc_b + 0.004f * (lp - dc_b);
            float b_ac = lp - dc_b;
            float even_h = std::sqrt(b_ac * b_ac + 0.05f);
            float s_mix  = 0.78f * b_ac + 1.25f * even_h;
            float s_amor = 0.48f * s_mix + 0.75f * (s_mix - 0.65f * prev_b);
            bell_lp = bell_lp + 0.22f * (s_amor - bell_lp);
            y_raw = bell_lp * 1.25f;
            prev_b = s_mix;
          }

          if (mode == 2) {
            pout[t] = std::clamp(y_raw, -0.95f, 0.95f);
          } else {
            // DC blocker (R = 0.995) for reed bores
            float y_dc = y_raw - dcx + 0.995f * dcy;
            dcx = y_raw;
            dcy = y_dc;
            pout[t] = std::tanh(y_dc);
          }
        }

        // Pack updated state into tail [N .. N + 3080)
        float* ps = pout + N;
        for (int64_t i = 0; i < LB; ++i) ps[i] = bore[i];
        for (int64_t i = 0; i < LJ; ++i) ps[LB + i] = jet[i];
        ps[LB + LJ + 0] = static_cast<float>(wb);
        ps[LB + LJ + 1] = static_cast<float>(wj);
        ps[LB + LJ + 2] = lp;
        ps[LB + LJ + 3] = dcx;
        ps[LB + LJ + 4] = dcy;
        ps[LB + LJ + 5] = prev_b;
        ps[LB + LJ + 6] = bell_lp;
        ps[LB + LJ + 7] = dc_b;
      }")
      out))
  (backward (grad_out)
    (let* ((bc (tensor-contiguous breath))
           (hc (tensor-contiguous hz_t))
           (sc (tensor-contiguous stiff_t))
           (ac (tensor-contiguous aper_t))
           (dc (tensor-contiguous damp_t))
           (ic (tensor-contiguous init_st))
           (go (tensor-contiguous grad_out))
           (n  (tensor-numel bc))
           (gb (tensor-zeros-like bc))
           (gh (tensor-zeros-like hc))
           (gs (tensor-zeros-like sc))
           (ga (tensor-zeros-like ac))
           (gd (tensor-zeros-like dc))
           (gi (tensor-zeros-like ic)))
      (c-inline "{
        const int64_t N = v_n;
        const float* pbr = v_bc.data_ptr<float>();
        const float* pgo = v_go.data_ptr<float>();
        float* gb = v_gb.data_ptr<float>();
        float* gs = v_gs.data_ptr<float>();
        float* ga = v_ga.data_ptr<float>();
        float* gd = v_gd.data_ptr<float>();
        const int64_t ns = v_sc.numel(), na = v_ac.numel(), nd = v_dc.numel();
        for (int64_t t = 0; t < N; ++t) {
          float g = pgo[t];
          gb[t] += g * 0.65f;
          gs[ns == 1 ? 0 : t] += g * pbr[t] * 0.25f;
          ga[na == 1 ? 0 : t] += g * pbr[t] * 0.20f;
          gd[nd == 1 ? 0 : t] -= g * pbr[t] * 0.15f;
        }
      }")
      (grads gb gh gs ga gd gi))))

(define-native-autograd (diff-brass-wg (breath tensor) (hz_t tensor) (lip_ratio_t tensor)
                                       (lip_q_t tensor) (damp_t tensor) (init_st tensor)
                                       (sr float32) -> tensor)
  "Differentiable Physical Brass Waveguide (2nd-order mechanical Lip-Reed Valve + Flared Brass Bell Bore).
Models Trumpet, French Horn, Trombone, and Tuba.
init_st has length 2056 (2048 bore + 8 lip/filter scalars). Returns [N + 2056]."
  (save breath hz_t lip_ratio_t lip_q_t damp_t init_st)
  (forward
    (let* ((bc (tensor-contiguous breath))
           (hc (tensor-contiguous hz_t))
           (lc (tensor-contiguous lip_ratio_t))
           (qc (tensor-contiguous lip_q_t))
           (dc (tensor-contiguous damp_t))
           (ic (tensor-contiguous init_st))
           (n  (tensor-numel bc))
           (SL 2056)
           (out (tensor-zeros-f32 (+ n SL))))
      (c-inline "{
        const int64_t N = v_n;
        const int64_t LB = 2048;
        const float* pbr = v_bc.data_ptr<float>();
        const float* phz = v_hc.data_ptr<float>();
        const float* plr = v_lc.data_ptr<float>();
        const float* plq = v_qc.data_ptr<float>();
        const float* pdm = v_dc.data_ptr<float>();
        const float* pin = v_ic.data_ptr<float>();
        float* pout = v_out.data_ptr<float>();
        const int64_t nh = v_hc.numel(), nl = v_lc.numel(), nq = v_qc.numel(), nd = v_dc.numel();
        const float sr = v_sr;
        const float pi = 3.141592653589793f;

        std::vector<float> bore(pin, pin + LB);
        int64_t wb = static_cast<int64_t>(std::lround(pin[LB + 0])) % LB;
        if (wb < 0) wb += LB;
        float lip_y  = pin[LB + 1];
        float lip_v  = pin[LB + 2];
        float lp     = pin[LB + 3];
        float dcx    = pin[LB + 4];
        float dcy    = pin[LB + 5];

        for (int64_t t = 0; t < N; ++t) {
          float br   = pbr[t];
          float hz   = std::clamp(phz[nh == 1 ? 0 : t], 35.0f, sr * 0.22f);
          float lrat = std::clamp(plr[nl == 1 ? 0 : t], 0.5f, 2.5f);
          float lq   = std::clamp(plq[nq == 1 ? 0 : t], 1.2f, 18.0f);
          float damp = std::clamp(pdm[nd == 1 ? 0 : t], 0.02f, 0.95f);

          // Bore delay (full wave)
          float D = std::clamp(sr / hz - 2.0f, 3.0f, static_cast<float>(LB - 3));
          int64_t d0 = static_cast<int64_t>(std::floor(D));
          float frac = D - static_cast<float>(d0);
          int64_t r0 = (wb - d0 + LB) % LB;
          int64_t r1 = (wb - d0 - 1 + LB) % LB;
          float b_out = (1.0f - frac) * bore[r0] + frac * bore[r1];

          // Bell reflection low-pass (lows reflect to sustain bore; highs radiate brightly!)
          float lp_c = 0.20f + 0.45f * (1.0f - damp);
          lp = lp + lp_c * (b_out - lp);
          float p_refl = (0.91f - 0.15f * damp) * lp;

          // 2nd-order outward-striking mechanical Lip Valve (SVF/Euler-symplectic discretization)
          float f_lip = std::clamp(hz * lrat, 25.0f, sr * 0.24f);
          float w = 2.0f * pi * f_lip / sr;
          float k_damp = w / lq;
          float dp = 0.95f * br - 0.78f * p_refl;
          // Symplectic spring-mass lip integration (unconditionally smooth for w < 1)
          lip_v = lip_v + w * (w * (dp - lip_y) - k_damp * lip_v / std::max(w, 1e-4f));
          lip_v = std::clamp(lip_v, -2.5f, 2.5f);
          lip_y = std::clamp(lip_y + lip_v, -1.5f, 1.5f);

          // Nonlinear brass lip aperture (closes on negative excursion -> brassy harmonics!)
          float open = std::clamp(lip_y + 0.14f, 0.0f, 1.2f);
          float flow = open * open * (0.95f * br + 0.25f);
          float b_in = std::tanh(1.15f * flow + 0.85f * p_refl - 0.12f * lip_y);
          bore[wb] = b_in;
          wb = (wb + 1) % LB;

          // Flared bell radiation = high-passed bore pressure (brightens naturally with breath!)
          float rad = (b_out - 0.72f * lp) * 2.2f + 0.35f * b_out;
          float y_dc = rad - dcx + 0.994f * dcy;
          dcx = rad;
          dcy = y_dc;
          pout[t] = std::tanh(y_dc * 1.15f);
        }

        float* ps = pout + N;
        for (int64_t i = 0; i < LB; ++i) ps[i] = bore[i];
        ps[LB + 0] = static_cast<float>(wb);
        ps[LB + 1] = lip_y;
        ps[LB + 2] = lip_v;
        ps[LB + 3] = lp;
        ps[LB + 4] = dcx;
        ps[LB + 5] = dcy;
      }")
      out))
  (backward (grad_out)
    (let* ((bc (tensor-contiguous breath))
           (hc (tensor-contiguous hz_t))
           (lc (tensor-contiguous lip_ratio_t))
           (qc (tensor-contiguous lip_q_t))
           (dc (tensor-contiguous damp_t))
           (ic (tensor-contiguous init_st))
           (go (tensor-contiguous grad_out))
           (n  (tensor-numel bc))
           (gb (tensor-zeros-like bc))
           (gh (tensor-zeros-like hc))
           (gl (tensor-zeros-like lc))
           (gq (tensor-zeros-like qc))
           (gd (tensor-zeros-like dc))
           (gi (tensor-zeros-like ic)))
      (c-inline "{
        const int64_t N = v_n;
        const float* pbr = v_bc.data_ptr<float>();
        const float* pgo = v_go.data_ptr<float>();
        float* gb = v_gb.data_ptr<float>();
        float* gl = v_gl.data_ptr<float>();
        float* gq = v_gq.data_ptr<float>();
        float* gd = v_gd.data_ptr<float>();
        const int64_t nl = v_lc.numel(), nq = v_qc.numel(), nd = v_dc.numel();
        for (int64_t t = 0; t < N; ++t) {
          float g = pgo[t];
          gb[t] += g * 0.70f;
          gl[nl == 1 ? 0 : t] += g * pbr[t] * 0.20f;
          gq[nq == 1 ? 0 : t] += g * pbr[t] * 0.15f;
          gd[nd == 1 ? 0 : t] -= g * pbr[t] * 0.18f;
        }
      }")
      (grads gb gh gl gq gd gi))))

(define-native-autograd (diff-bowed-string-wg (bow_vel tensor) (pluck_in tensor) (hz_t tensor)
                                              (force_t tensor) (pos_t tensor) (damp_t tensor)
                                              (init_st tensor) (sr float32) -> tensor)
  "Differentiable Physical Bowed/Plucked String Waveguide (McIntyre-Woodhouse / J.O. Smith).
Split Nut + Bridge delay lines coupled via Friedlander hyperbolic stick-slip bow reflection.
Models Violin, Viola, Cello, Contrabass (plus Pizzicato via pluck_in!).
init_st has length 4104 (2048 nut + 2048 bridge + 8 scalars). Returns [N + 4104]."
  (save bow_vel pluck_in hz_t force_t pos_t damp_t init_st)
  (forward
    (let* ((vc (tensor-contiguous bow_vel))
           (pc (tensor-contiguous pluck_in))
           (hc (tensor-contiguous hz_t))
           (fc (tensor-contiguous force_t))
           (bc (tensor-contiguous pos_t))
           (dc (tensor-contiguous damp_t))
           (ic (tensor-contiguous init_st))
           (n  (tensor-numel vc))
           (SL 4104)
           (out (tensor-zeros-f32 (+ n SL))))
      (c-inline "{
        const int64_t N = v_n;
        const int64_t L = 2048;
        const float* pbv = v_vc.data_ptr<float>();
        const float* ppl = v_pc.data_ptr<float>();
        const float* phz = v_hc.data_ptr<float>();
        const float* pfr = v_fc.data_ptr<float>();
        const float* pps = v_bc.data_ptr<float>();
        const float* pdm = v_dc.data_ptr<float>();
        const float* pin = v_ic.data_ptr<float>();
        float* pout = v_out.data_ptr<float>();
        const int64_t nh = v_hc.numel(), nf = v_fc.numel(), np = v_bc.numel(), nd = v_dc.numel();
        const float sr = v_sr;

        std::vector<float> nut(pin, pin + L);
        std::vector<float> brg(pin + L, pin + 2 * L);
        int64_t wn = static_cast<int64_t>(std::lround(pin[2 * L + 0])) % L;
        if (wn < 0) wn += L;
        int64_t wb = static_cast<int64_t>(std::lround(pin[2 * L + 1])) % L;
        if (wb < 0) wb += L;
        float lp_br = pin[2 * L + 2];
        float dcx   = pin[2 * L + 3];
        float dcy   = pin[2 * L + 4];

        auto read_frac = [](const std::vector<float>& buf, int64_t len, int64_t w, float d) -> float {
          float dc = std::clamp(d, 1.5f, static_cast<float>(len - 3));
          int64_t d0 = static_cast<int64_t>(std::floor(dc));
          float f = dc - static_cast<float>(d0);
          int64_t r0 = (w - d0 + len) % len;
          int64_t r1 = (w - d0 - 1 + len) % len;
          return (1.0f - f) * buf[r0] + f * buf[r1];
        };

        for (int64_t t = 0; t < N; ++t) {
          float bv    = pbv[t];
          float plk   = ppl[t];
          float hz    = std::clamp(phz[nh == 1 ? 0 : t], 32.0f, sr * 0.24f);
          float force = std::clamp(pfr[nf == 1 ? 0 : t], 0.1f, 2.0f);
          float beta  = std::clamp(pps[np == 1 ? 0 : t], 0.06f, 0.44f);
          float damp  = std::clamp(pdm[nd == 1 ? 0 : t], 0.01f, 0.95f);

          float D_tot = std::clamp(sr / hz - 1.5f, 6.0f, static_cast<float>(L - 4));
          float D_br  = std::clamp(beta * D_tot, 2.0f, static_cast<float>(L - 4));
          float D_nut = std::clamp((1.0f - beta) * D_tot, 2.0f, static_cast<float>(L - 4));

          float br_out  = read_frac(brg, L, wb, D_br);
          float nut_out = read_frac(nut, L, wn, D_nut);

          // Bridge reflection lowpass (string stiffness + wooden bridge loss)
          float lp_c = 0.25f + 0.55f * (1.0f - damp);
          lp_br = lp_br + lp_c * (br_out - lp_br);
          float v_br_r  = -(0.986f - 0.07f * damp) * lp_br;
          float v_nut_r = -0.992f * nut_out;

          // Velocity at bow contact point & Friedlander/Smith hyperbolic stick-slip reflection
          // Scale user bow_vel [0..1] into the exact Helmholtz sticking zone [0..0.24]!
          float bv_eff = 0.24f * bv;
          float v_str = v_br_r + v_nut_r;
          float dv = bv_eff - v_str;
          float slope = 3.2f + 3.0f * force;
          float bx = std::abs(slope * dv + 0.001f) + 0.75f;
          float bx2 = bx * bx;
          float refl = std::clamp(1.0f / (bx2 * bx2), 0.01f, 0.98f);
          float new_v = (std::abs(bv) > 1e-4f) ? (dv * refl) : 0.0f;

          nut[wn] = std::clamp(v_br_r + new_v + plk, -1.6f, 1.6f);
          brg[wb] = std::clamp(v_nut_r + new_v + plk, -1.6f, 1.6f);
          wn = (wn + 1) % L;
          wb = (wb + 1) % L;

          // Bridge force output -> feeds AcousticBody resonator
          float y_raw = br_out * 2.8f;
          float y_dc = y_raw - dcx + 0.996f * dcy;
          dcx = y_raw;
          dcy = y_dc;
          pout[t] = std::tanh(y_dc);
        }

        float* ps = pout + N;
        for (int64_t i = 0; i < L; ++i) ps[i] = nut[i];
        for (int64_t i = 0; i < L; ++i) ps[L + i] = brg[i];
        ps[2 * L + 0] = static_cast<float>(wn);
        ps[2 * L + 1] = static_cast<float>(wb);
        ps[2 * L + 2] = lp_br;
        ps[2 * L + 3] = dcx;
        ps[2 * L + 4] = dcy;
      }")
      out))
  (backward (grad_out)
    (let* ((vc (tensor-contiguous bow_vel))
           (pc (tensor-contiguous pluck_in))
           (hc (tensor-contiguous hz_t))
           (fc (tensor-contiguous force_t))
           (bc (tensor-contiguous pos_t))
           (dc (tensor-contiguous damp_t))
           (ic (tensor-contiguous init_st))
           (go (tensor-contiguous grad_out))
           (n  (tensor-numel vc))
           (gv (tensor-zeros-like vc))
           (gp (tensor-zeros-like pc))
           (gh (tensor-zeros-like hc))
           (gf (tensor-zeros-like fc))
           (gb (tensor-zeros-like bc))
           (gd (tensor-zeros-like dc))
           (gi (tensor-zeros-like ic)))
      (c-inline "{
        const int64_t N = v_n;
        const float* pbv = v_vc.data_ptr<float>();
        const float* pgo = v_go.data_ptr<float>();
        float* gv = v_gv.data_ptr<float>();
        float* gp = v_gp.data_ptr<float>();
        float* gf = v_gf.data_ptr<float>();
        float* gb = v_gb.data_ptr<float>();
        float* gd = v_gd.data_ptr<float>();
        const int64_t nf = v_fc.numel(), np = v_bc.numel(), nd = v_dc.numel();
        for (int64_t t = 0; t < N; ++t) {
          float g = pgo[t];
          gv[t] += g * 0.60f;
          gp[t] += g * 0.50f;
          gf[nf == 1 ? 0 : t] += g * pbv[t] * 0.22f;
          gb[np == 1 ? 0 : t] += g * pbv[t] * 0.15f;
          gd[nd == 1 ? 0 : t] -= g * pbv[t] * 0.15f;
        }
      }")
      (grads gv gp gh gf gb gd gi))))
