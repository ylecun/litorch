// src/music_linux.cpp — LiTorch Linux Music Interface (ALSA PCM + ALSA Sequencer MIDI)
//
// Targets ALSA (`libasound`), which integrates natively with PipeWire ("pipewire" / "default"
// PCM + PipeWire's automatic ALSA Sequencer MIDI 1.0/2.0 bridge in qpwgraph/DAWs) while also
// working directly on bare ALSA hardware (`hw:0,0`) or `"null"` (headless testing).
//
// Build: `make music` -> `build/liblitorch_music.so`

#include "litorch_ffi.hpp"

#include <alsa/asoundlib.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <poll.h>
#include <string>
#include <thread>
#include <vector>

namespace litorch_music {

using namespace litorch;

namespace {

// ==================== Audio PCM Output (Sync + Lock-Free Async Ring Buffer) ====================

struct PcmOutStream {
    snd_pcm_t* pcm = nullptr;
    std::string device;
    unsigned int sample_rate = 48000;
    unsigned int channels = 2;
    snd_pcm_uframes_t period_frames = 256;
    bool async_mode = false;

    // Thread + queue for non-blocking background audio streaming
    std::mutex mu;
    std::condition_variable cv;
    std::deque<float> ring;  // interleaved samples
    size_t max_ring_samples = 48000 * 2 * 4;  // ~4 seconds cap
    std::atomic<bool> stop_flag{false};
    std::thread worker;

    ~PcmOutStream() { close(); }

    void open(const std::string& dev, unsigned int sr, unsigned int ch,
              unsigned int period, bool use_async) {
        device = dev;
        sample_rate = sr;
        channels = ch;
        period_frames = period;
        async_mode = use_async;
        max_ring_samples = static_cast<size_t>(sr) * ch * 4;

        int err = snd_pcm_open(&pcm, dev.c_str(), SND_PCM_STREAM_PLAYBACK, 0);
        if (err < 0) {
            throw LispError("music-audio-out-open: snd_pcm_open('" + dev + "') failed: " +
                            snd_strerror(err));
        }

        snd_pcm_hw_params_t* hw = nullptr;
        snd_pcm_hw_params_alloca(&hw);
        snd_pcm_hw_params_any(pcm, hw);
        snd_pcm_hw_params_set_access(pcm, hw, SND_PCM_ACCESS_RW_INTERLEAVED);

        err = snd_pcm_hw_params_set_format(pcm, hw, SND_PCM_FORMAT_FLOAT_LE);
        if (err < 0) {
            snd_pcm_close(pcm);
            pcm = nullptr;
            throw LispError("music-audio-out-open: FLOAT_LE format not supported on '" + dev + "': " +
                            snd_strerror(err));
        }

        unsigned int actual_ch = ch;
        err = snd_pcm_hw_params_set_channels_near(pcm, hw, &actual_ch);
        if (err < 0) {
            snd_pcm_close(pcm);
            pcm = nullptr;
            throw LispError("music-audio-out-open: set_channels failed: " + std::string(snd_strerror(err)));
        }
        channels = actual_ch;

        unsigned int actual_sr = sr;
        err = snd_pcm_hw_params_set_rate_near(pcm, hw, &actual_sr, nullptr);
        if (err < 0) {
            snd_pcm_close(pcm);
            pcm = nullptr;
            throw LispError("music-audio-out-open: set_rate failed: " + std::string(snd_strerror(err)));
        }
        sample_rate = actual_sr;

        snd_pcm_uframes_t pf = period;
        snd_pcm_hw_params_set_period_size_near(pcm, hw, &pf, nullptr);
        period_frames = pf > 0 ? pf : period;

        snd_pcm_uframes_t bf = period_frames * 4;
        snd_pcm_hw_params_set_buffer_size_near(pcm, hw, &bf);

        err = snd_pcm_hw_params(pcm, hw);
        if (err < 0) {
            snd_pcm_close(pcm);
            pcm = nullptr;
            throw LispError("music-audio-out-open: snd_pcm_hw_params failed: " + std::string(snd_strerror(err)));
        }

        err = snd_pcm_prepare(pcm);
        if (err < 0) {
            snd_pcm_close(pcm);
            pcm = nullptr;
            throw LispError("music-audio-out-open: snd_pcm_prepare failed: " + std::string(snd_strerror(err)));
        }

        if (async_mode) {
            stop_flag.store(false);
            worker = std::thread([this]() { this->audio_loop(); });
        }
    }

    int64_t write_interleaved(const float* data, int64_t frames) {
        if (!pcm || frames <= 0) return 0;
        int64_t written = 0;
        while (written < frames) {
            snd_pcm_sframes_t rc = snd_pcm_writei(
                pcm, data + written * channels,
                static_cast<snd_pcm_uframes_t>(frames - written));
            if (rc == -EPIPE) {
                snd_pcm_prepare(pcm);
                continue;
            } else if (rc == -ESTRPIPE) {
                while ((rc = snd_pcm_resume(pcm)) == -EAGAIN) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                if (rc < 0) snd_pcm_prepare(pcm);
                continue;
            } else if (rc < 0) {
                rc = snd_pcm_recover(pcm, static_cast<int>(rc), 1);
                if (rc < 0) {
                    throw LispError("music-audio-write!: ALSA write failed: " +
                                    std::string(snd_strerror(static_cast<int>(rc))));
                }
                continue;
            }
            written += rc;
        }
        return written;
    }

    void push_interleaved(const float* data, int64_t frames) {
        if (!pcm || frames <= 0) return;
        size_t n_samples = static_cast<size_t>(frames) * channels;
        std::unique_lock<std::mutex> lk(mu);
        // Backpressure if ring buffer is full
        cv.wait(lk, [&]() {
            return stop_flag.load() || (ring.size() + n_samples <= max_ring_samples) || ring.empty();
        });
        if (stop_flag.load()) return;
        ring.insert(ring.end(), data, data + n_samples);
        lk.unlock();
        cv.notify_all();
    }

    void audio_loop() {
        const size_t chunk_samples = static_cast<size_t>(period_frames) * channels;
        std::vector<float> buf(chunk_samples, 0.0f);
        while (!stop_flag.load()) {
            size_t got = 0;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait_for(lk, std::chrono::milliseconds(10), [&]() {
                    return stop_flag.load() || !ring.empty();
                });
                if (stop_flag.load()) break;
                got = std::min(chunk_samples, ring.size());
                for (size_t i = 0; i < got; ++i) {
                    buf[i] = ring.front();
                    ring.pop_front();
                }
                if (got > 0) cv.notify_all();
            }
            if (got == 0) continue;
            if (got < chunk_samples) {
                std::fill(buf.begin() + static_cast<std::ptrdiff_t>(got), buf.end(), 0.0f);
            }
            int64_t frames = static_cast<int64_t>(period_frames);
            try {
                write_interleaved(buf.data(), frames);
            } catch (...) {
                // Keep real-time thread resilient on transient xruns
                if (pcm) snd_pcm_prepare(pcm);
            }
        }
    }

    int64_t queued_frames() {
        std::lock_guard<std::mutex> lk(mu);
        return static_cast<int64_t>(ring.size() / std::max<unsigned int>(1, channels));
    }

    void drain() {
        if (async_mode) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&]() { return stop_flag.load() || ring.empty(); });
        }
        if (pcm) snd_pcm_drain(pcm);
    }

    void close() {
        stop_flag.store(true);
        cv.notify_all();
        if (worker.joinable()) worker.join();
        if (pcm) {
            snd_pcm_drop(pcm);
            snd_pcm_close(pcm);
            pcm = nullptr;
        }
    }
};

// ==================== Audio PCM Input (Capture) ====================

struct PcmInStream {
    snd_pcm_t* pcm = nullptr;
    std::string device;
    unsigned int sample_rate = 48000;
    unsigned int channels = 1;
    snd_pcm_uframes_t period_frames = 256;

    ~PcmInStream() { close(); }

    void open(const std::string& dev, unsigned int sr, unsigned int ch, unsigned int period) {
        device = dev;
        sample_rate = sr;
        channels = ch;
        period_frames = period;

        int err = snd_pcm_open(&pcm, dev.c_str(), SND_PCM_STREAM_CAPTURE, 0);
        if (err < 0) {
            throw LispError("music-audio-in-open: snd_pcm_open('" + dev + "') failed: " +
                            snd_strerror(err));
        }

        snd_pcm_hw_params_t* hw = nullptr;
        snd_pcm_hw_params_alloca(&hw);
        snd_pcm_hw_params_any(pcm, hw);
        snd_pcm_hw_params_set_access(pcm, hw, SND_PCM_ACCESS_RW_INTERLEAVED);
        err = snd_pcm_hw_params_set_format(pcm, hw, SND_PCM_FORMAT_FLOAT_LE);
        if (err < 0) {
            snd_pcm_close(pcm);
            pcm = nullptr;
            throw LispError("music-audio-in-open: FLOAT_LE not supported: " + std::string(snd_strerror(err)));
        }

        unsigned int actual_ch = ch;
        snd_pcm_hw_params_set_channels_near(pcm, hw, &actual_ch);
        channels = actual_ch;

        unsigned int actual_sr = sr;
        snd_pcm_hw_params_set_rate_near(pcm, hw, &actual_sr, nullptr);
        sample_rate = actual_sr;

        snd_pcm_uframes_t pf = period;
        snd_pcm_hw_params_set_period_size_near(pcm, hw, &pf, nullptr);
        period_frames = pf > 0 ? pf : period;

        snd_pcm_uframes_t bf = period_frames * 4;
        snd_pcm_hw_params_set_buffer_size_near(pcm, hw, &bf);

        err = snd_pcm_hw_params(pcm, hw);
        if (err < 0) {
            snd_pcm_close(pcm);
            pcm = nullptr;
            throw LispError("music-audio-in-open: snd_pcm_hw_params failed: " + std::string(snd_strerror(err)));
        }
        snd_pcm_prepare(pcm);
    }

    torch::Tensor read_frames(int64_t frames) {
        if (!pcm) throw LispError("music-audio-read: capture stream is closed");
        if (frames <= 0) {
            return (channels == 1) ? torch::zeros({0}, torch::kFloat32)
                                   : torch::zeros({static_cast<int64_t>(channels), 0}, torch::kFloat32);
        }
        std::vector<float> buf(static_cast<size_t>(frames) * channels, 0.0f);
        int64_t got = 0;
        while (got < frames) {
            snd_pcm_sframes_t rc = snd_pcm_readi(
                pcm, buf.data() + got * channels,
                static_cast<snd_pcm_uframes_t>(frames - got));
            if (rc == -EPIPE) {
                snd_pcm_prepare(pcm);
                continue;
            } else if (rc < 0) {
                rc = snd_pcm_recover(pcm, static_cast<int>(rc), 1);
                if (rc < 0) {
                    throw LispError("music-audio-read: ALSA capture failed: " +
                                    std::string(snd_strerror(static_cast<int>(rc))));
                }
                continue;
            }
            got += rc;
        }
        if (channels == 1) {
            auto t = torch::empty({frames}, torch::kFloat32);
            std::memcpy(t.data_ptr<float>(), buf.data(), static_cast<size_t>(frames) * sizeof(float));
            return t;
        }
        auto t = torch::empty({static_cast<int64_t>(channels), frames}, torch::kFloat32);
        float* dst = t.data_ptr<float>();
        for (int64_t i = 0; i < frames; ++i) {
            for (unsigned int c = 0; c < channels; ++c) {
                dst[c * frames + i] = buf[static_cast<size_t>(i * channels + c)];
            }
        }
        return t;
    }

    void close() {
        if (pcm) {
            snd_pcm_drop(pcm);
            snd_pcm_close(pcm);
            pcm = nullptr;
        }
    }
};

// ==================== ALSA Sequencer MIDI Client ====================

struct MidiClient {
    snd_seq_t* seq = nullptr;
    int client_id = -1;
    int port_id = -1;
    std::string client_name;
    std::string port_name;

    ~MidiClient() { close(); }

    void open(const std::string& cname, const std::string& pname, bool can_in, bool can_out) {
        client_name = cname;
        port_name = pname;
        int err = snd_seq_open(&seq, "default", SND_SEQ_OPEN_DUPLEX, SND_SEQ_NONBLOCK);
        if (err < 0) {
            throw LispError("music-midi-open: snd_seq_open failed: " + std::string(snd_strerror(err)));
        }
        snd_seq_set_client_name(seq, cname.c_str());
        client_id = snd_seq_client_id(seq);

        unsigned int caps = 0;
        if (can_in)  caps |= SND_SEQ_PORT_CAP_WRITE | SND_SEQ_PORT_CAP_SUBS_WRITE;
        if (can_out) caps |= SND_SEQ_PORT_CAP_READ  | SND_SEQ_PORT_CAP_SUBS_READ;
        unsigned int type = SND_SEQ_PORT_TYPE_MIDI_GENERIC | SND_SEQ_PORT_TYPE_APPLICATION;

        port_id = snd_seq_create_simple_port(seq, pname.c_str(), caps, type);
        if (port_id < 0) {
            snd_seq_close(seq);
            seq = nullptr;
            throw LispError("music-midi-open: create_simple_port failed: " +
                            std::string(snd_strerror(port_id)));
        }
    }

    void send_ev(snd_seq_event_t& ev, bool flush_now = true) {
        if (!seq) throw LispError("music-midi: port is closed");
        snd_seq_ev_set_source(&ev, static_cast<unsigned char>(port_id));
        snd_seq_ev_set_subs(&ev);
        snd_seq_ev_set_direct(&ev);
        int err = snd_seq_event_output(seq, &ev);
        if (err < 0) {
            throw LispError("music-midi: event output failed: " + std::string(snd_strerror(err)));
        }
        if (flush_now) snd_seq_drain_output(seq);
    }

    void close() {
        if (seq) {
            if (port_id >= 0) snd_seq_delete_simple_port(seq, port_id);
            snd_seq_close(seq);
            seq = nullptr;
            port_id = -1;
            client_id = -1;
        }
    }
};

// Helpers to wrap/unwrap PointerObj handles
Val wrap_pcm_out(PcmOutStream* s) {
    return Val::adopt(new PointerObj(s, "AlsaPcmOut", [](void* p) {
        delete static_cast<PcmOutStream*>(p);
    }));
}
PcmOutStream* unwrap_pcm_out(const Val& v, const char* ctx) {
    if (!v.is_pointer() || v.as_pointer()->tag() != "AlsaPcmOut") {
        throw LispError(std::string(ctx) + ": expected AlsaPcmOut handle");
    }
    auto* s = static_cast<PcmOutStream*>(v.as_pointer()->ptr());
    if (!s) throw LispError(std::string(ctx) + ": null AlsaPcmOut handle");
    return s;
}

Val wrap_pcm_in(PcmInStream* s) {
    return Val::adopt(new PointerObj(s, "AlsaPcmIn", [](void* p) {
        delete static_cast<PcmInStream*>(p);
    }));
}
PcmInStream* unwrap_pcm_in(const Val& v, const char* ctx) {
    if (!v.is_pointer() || v.as_pointer()->tag() != "AlsaPcmIn") {
        throw LispError(std::string(ctx) + ": expected AlsaPcmIn handle");
    }
    auto* s = static_cast<PcmInStream*>(v.as_pointer()->ptr());
    if (!s) throw LispError(std::string(ctx) + ": null AlsaPcmIn handle");
    return s;
}

Val wrap_midi(MidiClient* m) {
    return Val::adopt(new PointerObj(m, "AlsaMidi", [](void* p) {
        delete static_cast<MidiClient*>(p);
    }));
}
MidiClient* unwrap_midi(const Val& v, const char* ctx) {
    if (!v.is_pointer() || v.as_pointer()->tag() != "AlsaMidi") {
        throw LispError(std::string(ctx) + ": expected AlsaMidi handle");
    }
    auto* m = static_cast<MidiClient*>(v.as_pointer()->ptr());
    if (!m) throw LispError(std::string(ctx) + ": null AlsaMidi handle");
    return m;
}

// Convert 1D [N] or 2D [C, N] tensor to interleaved float buffer matching target `channels`.
std::vector<float> tensor_to_interleaved(const torch::Tensor& input, unsigned int target_ch, int64_t& out_frames) {
    auto xc = input.detach().to(torch::kCPU, torch::kFloat32).contiguous();
    if (xc.dim() == 1) {
        out_frames = xc.size(0);
        const float* xp = xc.data_ptr<float>();
        std::vector<float> buf(static_cast<size_t>(out_frames) * target_ch);
        for (int64_t i = 0; i < out_frames; ++i) {
            float v = xp[i];
            for (unsigned int c = 0; c < target_ch; ++c) {
                buf[static_cast<size_t>(i * target_ch + c)] = v;
            }
        }
        return buf;
    } else if (xc.dim() == 2) {
        unsigned int in_ch = static_cast<unsigned int>(xc.size(0));
        out_frames = xc.size(1);
        const float* xp = xc.data_ptr<float>();
        std::vector<float> buf(static_cast<size_t>(out_frames) * target_ch);
        for (int64_t i = 0; i < out_frames; ++i) {
            for (unsigned int c = 0; c < target_ch; ++c) {
                unsigned int sc = (c < in_ch) ? c : (in_ch - 1);
                buf[static_cast<size_t>(i * target_ch + c)] = xp[sc * out_frames + i];
            }
        }
        return buf;
    }
    throw LispError("music-audio: expected 1D [N] or 2D [C, N] float tensor");
}

// Convert an ALSA sequencer event to a Scheme list:
//   (note-on ch note vel) | (note-off ch note vel) | (cc ch param val) |
//   (program-change ch val) | (pitch-bend ch val) | (aftertouch ch val) |
//   (poly-pressure ch note val) | (clock) | (start) | (stop) | (continue) |
//   (sysex (b0 b1 ...)) | () for non-MIDI system events
Val decode_midi_event(const snd_seq_event_t* ev) {
    if (!ev) return Val::nil();
    switch (ev->type) {
        case SND_SEQ_EVENT_NOTEON:
            if (ev->data.note.velocity == 0) {
                return vec_to_list({make_symbol("note-off"),
                                    Val::make_int(ev->data.note.channel),
                                    Val::make_int(ev->data.note.note),
                                    Val::make_int(0)});
            }
            return vec_to_list({make_symbol("note-on"),
                                Val::make_int(ev->data.note.channel),
                                Val::make_int(ev->data.note.note),
                                Val::make_int(ev->data.note.velocity)});
        case SND_SEQ_EVENT_NOTEOFF:
            return vec_to_list({make_symbol("note-off"),
                                Val::make_int(ev->data.note.channel),
                                Val::make_int(ev->data.note.note),
                                Val::make_int(ev->data.note.velocity)});
        case SND_SEQ_EVENT_CONTROLLER:
            return vec_to_list({make_symbol("cc"),
                                Val::make_int(ev->data.control.channel),
                                Val::make_int(ev->data.control.param),
                                Val::make_int(ev->data.control.value)});
        case SND_SEQ_EVENT_PGMCHANGE:
            return vec_to_list({make_symbol("program-change"),
                                Val::make_int(ev->data.control.channel),
                                Val::make_int(ev->data.control.value)});
        case SND_SEQ_EVENT_PITCHBEND:
            return vec_to_list({make_symbol("pitch-bend"),
                                Val::make_int(ev->data.control.channel),
                                Val::make_int(ev->data.control.value)});
        case SND_SEQ_EVENT_CHANPRESS:
            return vec_to_list({make_symbol("aftertouch"),
                                Val::make_int(ev->data.control.channel),
                                Val::make_int(ev->data.control.value)});
        case SND_SEQ_EVENT_KEYPRESS:
            return vec_to_list({make_symbol("poly-pressure"),
                                Val::make_int(ev->data.note.channel),
                                Val::make_int(ev->data.note.note),
                                Val::make_int(ev->data.note.velocity)});
        case SND_SEQ_EVENT_CLOCK:
            return vec_to_list({make_symbol("clock")});
        case SND_SEQ_EVENT_START:
            return vec_to_list({make_symbol("start")});
        case SND_SEQ_EVENT_STOP:
            return vec_to_list({make_symbol("stop")});
        case SND_SEQ_EVENT_CONTINUE:
            return vec_to_list({make_symbol("continue")});
        case SND_SEQ_EVENT_SYSEX: {
            const auto* ptr = static_cast<const uint8_t*>(ev->data.ext.ptr);
            std::vector<Val> bytes;
            bytes.reserve(ev->data.ext.len);
            for (unsigned int i = 0; i < ev->data.ext.len; ++i) {
                bytes.push_back(Val::make_int(ptr[i]));
            }
            return vec_to_list({make_symbol("sysex"), vec_to_list(bytes)});
        }
        default:
            return Val::nil();
    }
}

}  // namespace

}  // namespace litorch_music

extern "C" void litorch_init(litorch::EnvObj* env) {
    using namespace litorch;
    using namespace litorch_music;

    auto def = [&](const char* name, BuiltinFn fn) {
        litorch::ffi::register_raw(env, name, std::move(fn));
    };

    // ==================== Device & Port Discovery ====================

    def("music-audio-devices", [](const std::vector<Val>&, EnvObj*) -> Val {
        void** hints = nullptr;
        if (snd_device_name_hint(-1, "pcm", &hints) < 0 || !hints) {
            return Val::nil();
        }
        std::vector<Val> out;
        for (void** n = hints; *n != nullptr; ++n) {
            char* name = snd_device_name_get_hint(*n, "NAME");
            char* desc = snd_device_name_get_hint(*n, "DESC");
            char* ioid = snd_device_name_get_hint(*n, "IOID");
            if (name) {
                std::string dstr = desc ? desc : "";
                // Replace newlines in ALSA descriptions with " — "
                for (char& c : dstr) {
                    if (c == '\n') c = ' ';
                }
                std::string dir = ioid ? ioid : "Duplex";
                out.push_back(vec_to_list({make_string(name), make_string(dir), make_string(dstr)}));
            }
            if (name) std::free(name);
            if (desc) std::free(desc);
            if (ioid) std::free(ioid);
        }
        snd_device_name_free_hint(hints);
        return vec_to_list(out);
    });

    def("music-midi-ports", [](const std::vector<Val>&, EnvObj*) -> Val {
        snd_seq_t* seq = nullptr;
        int err = snd_seq_open(&seq, "default", SND_SEQ_OPEN_DUPLEX, SND_SEQ_NONBLOCK);
        if (err < 0) {
            throw LispError("music-midi-ports: snd_seq_open failed: " + std::string(snd_strerror(err)));
        }
        snd_seq_client_info_t* cinfo = nullptr;
        snd_seq_port_info_t* pinfo = nullptr;
        snd_seq_client_info_alloca(&cinfo);
        snd_seq_port_info_alloca(&pinfo);
        snd_seq_client_info_set_client(cinfo, -1);

        std::vector<Val> out;
        while (snd_seq_query_next_client(seq, cinfo) >= 0) {
            int cid = snd_seq_client_info_get_client(cinfo);
            std::string cname = snd_seq_client_info_get_name(cinfo);
            snd_seq_port_info_set_client(pinfo, cid);
            snd_seq_port_info_set_port(pinfo, -1);
            while (snd_seq_query_next_port(seq, pinfo) >= 0) {
                unsigned int caps = snd_seq_port_info_get_capability(pinfo);
                bool can_read = (caps & (SND_SEQ_PORT_CAP_READ | SND_SEQ_PORT_CAP_SUBS_READ)) ==
                                (SND_SEQ_PORT_CAP_READ | SND_SEQ_PORT_CAP_SUBS_READ);
                bool can_write = (caps & (SND_SEQ_PORT_CAP_WRITE | SND_SEQ_PORT_CAP_SUBS_WRITE)) ==
                                 (SND_SEQ_PORT_CAP_WRITE | SND_SEQ_PORT_CAP_SUBS_WRITE);
                if (!can_read && !can_write) continue;
                int pid = snd_seq_port_info_get_port(pinfo);
                std::string pname = snd_seq_port_info_get_name(pinfo);
                out.push_back(vec_to_list({
                    Val::make_int(cid),
                    Val::make_int(pid),
                    make_string(cname),
                    make_string(pname),
                    Val::make_bool(can_read),
                    Val::make_bool(can_write)
                }));
            }
        }
        snd_seq_close(seq);
        return vec_to_list(out);
    });

    // ==================== ALSA PCM Audio Output ====================
    // (music-pcm-out-open [device="default"] [sr=48000] [channels=2] [period=256] [async?=#f])
    def("music-pcm-out-open", [](const std::vector<Val>& args, EnvObj*) -> Val {
        std::string dev = (args.size() >= 1 && args[0].is_string()) ? args[0].as_string()->value() : "default";
        unsigned int sr = (args.size() >= 2) ? static_cast<unsigned int>(args[1].as_number()) : 48000;
        unsigned int ch = (args.size() >= 3) ? static_cast<unsigned int>(args[2].as_number()) : 2;
        unsigned int per = (args.size() >= 4) ? static_cast<unsigned int>(args[3].as_number()) : 256;
        bool use_async = (args.size() >= 5) ? args[4].is_truthy() : false;
        auto* s = new PcmOutStream();
        try {
            s->open(dev, sr, ch, per, use_async);
        } catch (...) {
            delete s;
            throw;
        }
        return wrap_pcm_out(s);
    });
    def("music-pcm-out-write!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* s = unwrap_pcm_out(args.at(0), "music-pcm-out-write!");
        if (!args.at(1).is_tensor()) throw LispError("music-pcm-out-write!: expected audio tensor");
        int64_t frames = 0;
        auto buf = tensor_to_interleaved(args.at(1).as_tensor()->tensor(), s->channels, frames);
        if (s->async_mode) {
            s->push_interleaved(buf.data(), frames);
            return Val::make_int(frames);
        }
        return Val::make_int(s->write_interleaved(buf.data(), frames));
    });
    def("music-pcm-out-queued", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(unwrap_pcm_out(args.at(0), "music-pcm-out-queued")->queued_frames());
    });
    def("music-pcm-out-sr", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(unwrap_pcm_out(args.at(0), "music-pcm-out-sr")->sample_rate);
    });
    def("music-pcm-out-channels", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(unwrap_pcm_out(args.at(0), "music-pcm-out-channels")->channels);
    });
    def("music-pcm-out-period", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(static_cast<int64_t>(unwrap_pcm_out(args.at(0), "music-pcm-out-period")->period_frames));
    });
    def("music-pcm-out-drain!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_pcm_out(args.at(0), "music-pcm-out-drain!")->drain();
        return Val::make_void();
    });
    def("music-pcm-out-close!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_pcm_out(args.at(0), "music-pcm-out-close!")->close();
        return Val::make_void();
    });

    // ==================== ALSA PCM Audio Input (Capture) ====================
    // (music-pcm-in-open [device="default"] [sr=48000] [channels=1] [period=256])
    def("music-pcm-in-open", [](const std::vector<Val>& args, EnvObj*) -> Val {
        std::string dev = (args.size() >= 1 && args[0].is_string()) ? args[0].as_string()->value() : "default";
        unsigned int sr = (args.size() >= 2) ? static_cast<unsigned int>(args[1].as_number()) : 48000;
        unsigned int ch = (args.size() >= 3) ? static_cast<unsigned int>(args[2].as_number()) : 1;
        unsigned int per = (args.size() >= 4) ? static_cast<unsigned int>(args[3].as_number()) : 256;
        auto* s = new PcmInStream();
        try {
            s->open(dev, sr, ch, per);
        } catch (...) {
            delete s;
            throw;
        }
        return wrap_pcm_in(s);
    });
    def("music-pcm-in-read", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* s = unwrap_pcm_in(args.at(0), "music-pcm-in-read");
        int64_t frames = static_cast<int64_t>(args.at(1).as_number());
        return make_tensor(s->read_frames(frames));
    });
    def("music-pcm-in-sr", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(unwrap_pcm_in(args.at(0), "music-pcm-in-sr")->sample_rate);
    });
    def("music-pcm-in-channels", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(unwrap_pcm_in(args.at(0), "music-pcm-in-channels")->channels);
    });
    def("music-pcm-in-close!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_pcm_in(args.at(0), "music-pcm-in-close!")->close();
        return Val::make_void();
    });

    // ==================== ALSA Sequencer MIDI ====================
    // (music-midi-open [client-name="LiTorch"] [port-name="MIDI"] [in?=#t] [out?=#t])
    def("music-midi-open", [](const std::vector<Val>& args, EnvObj*) -> Val {
        std::string cname = (args.size() >= 1 && args[0].is_string()) ? args[0].as_string()->value() : "LiTorch";
        std::string pname = (args.size() >= 2 && args[1].is_string()) ? args[1].as_string()->value() : "MIDI";
        bool can_in  = (args.size() >= 3) ? args[2].is_truthy() : true;
        bool can_out = (args.size() >= 4) ? args[3].is_truthy() : true;
        auto* m = new MidiClient();
        try {
            m->open(cname, pname, can_in, can_out);
        } catch (...) {
            delete m;
            throw;
        }
        return wrap_midi(m);
    });
    def("music-midi-address", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-address");
        return vec_to_list({Val::make_int(m->client_id), Val::make_int(m->port_id)});
    });
    def("music-midi-connect-to!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-connect-to!");
        int dst_c = static_cast<int>(args.at(1).as_int());
        int dst_p = static_cast<int>(args.at(2).as_int());
        int err = snd_seq_connect_to(m->seq, m->port_id, dst_c, dst_p);
        if (err < 0) {
            throw LispError("music-midi-connect-to!: failed (" + std::to_string(dst_c) + ":" +
                            std::to_string(dst_p) + "): " + snd_strerror(err));
        }
        return Val::make_bool(true);
    });
    def("music-midi-connect-from!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-connect-from!");
        int src_c = static_cast<int>(args.at(1).as_int());
        int src_p = static_cast<int>(args.at(2).as_int());
        int err = snd_seq_connect_from(m->seq, m->port_id, src_c, src_p);
        if (err < 0) {
            throw LispError("music-midi-connect-from!: failed (" + std::to_string(src_c) + ":" +
                            std::to_string(src_p) + "): " + snd_strerror(err));
        }
        return Val::make_bool(true);
    });
    def("music-midi-disconnect-to!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-disconnect-to!");
        snd_seq_disconnect_to(m->seq, m->port_id, static_cast<int>(args.at(1).as_int()),
                              static_cast<int>(args.at(2).as_int()));
        return Val::make_void();
    });
    def("music-midi-disconnect-from!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-disconnect-from!");
        snd_seq_disconnect_from(m->seq, m->port_id, static_cast<int>(args.at(1).as_int()),
                                static_cast<int>(args.at(2).as_int()));
        return Val::make_void();
    });

    // MIDI Send Operations
    def("music-midi-note-on!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-note-on!");
        int ch  = std::clamp(static_cast<int>(args.at(1).as_int()), 0, 15);
        int key = std::clamp(static_cast<int>(args.at(2).as_int()), 0, 127);
        int vel = (args.size() >= 4) ? std::clamp(static_cast<int>(args[3].as_int()), 0, 127) : 100;
        snd_seq_event_t ev;
        snd_seq_ev_clear(&ev);
        snd_seq_ev_set_noteon(&ev, ch, key, vel);
        m->send_ev(ev);
        return Val::make_void();
    });
    def("music-midi-note-off!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-note-off!");
        int ch  = std::clamp(static_cast<int>(args.at(1).as_int()), 0, 15);
        int key = std::clamp(static_cast<int>(args.at(2).as_int()), 0, 127);
        int vel = (args.size() >= 4) ? std::clamp(static_cast<int>(args[3].as_int()), 0, 127) : 0;
        snd_seq_event_t ev;
        snd_seq_ev_clear(&ev);
        snd_seq_ev_set_noteoff(&ev, ch, key, vel);
        m->send_ev(ev);
        return Val::make_void();
    });
    def("music-midi-cc!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-cc!");
        int ch  = std::clamp(static_cast<int>(args.at(1).as_int()), 0, 15);
        int cc  = std::clamp(static_cast<int>(args.at(2).as_int()), 0, 127);
        int val = std::clamp(static_cast<int>(args.at(3).as_int()), 0, 127);
        snd_seq_event_t ev;
        snd_seq_ev_clear(&ev);
        snd_seq_ev_set_controller(&ev, ch, cc, val);
        m->send_ev(ev);
        return Val::make_void();
    });
    def("music-midi-program-change!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-program-change!");
        int ch  = std::clamp(static_cast<int>(args.at(1).as_int()), 0, 15);
        int pgm = std::clamp(static_cast<int>(args.at(2).as_int()), 0, 127);
        snd_seq_event_t ev;
        snd_seq_ev_clear(&ev);
        snd_seq_ev_set_pgmchange(&ev, ch, pgm);
        m->send_ev(ev);
        return Val::make_void();
    });
    def("music-midi-pitch-bend!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-pitch-bend!");
        int ch  = std::clamp(static_cast<int>(args.at(1).as_int()), 0, 15);
        int val = std::clamp(static_cast<int>(args.at(2).as_int()), -8192, 8191);
        snd_seq_event_t ev;
        snd_seq_ev_clear(&ev);
        snd_seq_ev_set_pitchbend(&ev, ch, val);
        m->send_ev(ev);
        return Val::make_void();
    });
    def("music-midi-aftertouch!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-aftertouch!");
        int ch  = std::clamp(static_cast<int>(args.at(1).as_int()), 0, 15);
        int val = std::clamp(static_cast<int>(args.at(2).as_int()), 0, 127);
        snd_seq_event_t ev;
        snd_seq_ev_clear(&ev);
        snd_seq_ev_set_chanpress(&ev, ch, val);
        m->send_ev(ev);
        return Val::make_void();
    });
    def("music-midi-sysex!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-sysex!");
        auto items = list_to_vec(args.at(1), "music-midi-sysex!");
        std::vector<uint8_t> bytes;
        bytes.reserve(items.size() + 2);
        if (items.empty() || items.front().as_int() != 0xF0) bytes.push_back(0xF0);
        for (const auto& b : items) bytes.push_back(static_cast<uint8_t>(b.as_int() & 0xFF));
        if (bytes.back() != 0xF7) bytes.push_back(0xF7);
        snd_seq_event_t ev;
        snd_seq_ev_clear(&ev);
        snd_seq_ev_set_sysex(&ev, bytes.size(), bytes.data());
        m->send_ev(ev);
        return Val::make_void();
    });
    def("music-midi-realtime!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-realtime!");
        std::string kind = args.at(1).is_symbol() ? args.at(1).as_symbol()->name()
                                                  : args.at(1).as_string()->value();
        snd_seq_event_t ev;
        snd_seq_ev_clear(&ev);
        if (kind == "clock")         ev.type = SND_SEQ_EVENT_CLOCK;
        else if (kind == "start")    ev.type = SND_SEQ_EVENT_START;
        else if (kind == "stop")     ev.type = SND_SEQ_EVENT_STOP;
        else if (kind == "continue") ev.type = SND_SEQ_EVENT_CONTINUE;
        else throw LispError("music-midi-realtime!: expected 'clock, 'start, 'stop, or 'continue");
        m->send_ev(ev);
        return Val::make_void();
    });

    // MIDI Receive Operations (non-blocking poll + timed wait)
    def("music-midi-poll", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-poll");
        if (!m->seq) return Val::nil();
        std::vector<Val> events;
        while (true) {
            snd_seq_event_t* ev = nullptr;
            int rc = snd_seq_event_input(m->seq, &ev);
            if (rc == -EAGAIN || rc < 0 || !ev) break;
            Val decoded = decode_midi_event(ev);
            if (!decoded.is_nil()) events.push_back(std::move(decoded));
        }
        return vec_to_list(events);
    });
    def("music-midi-read", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-read");
        int timeout_ms = (args.size() >= 2) ? static_cast<int>(args[1].as_number()) : 1000;
        if (!m->seq) return Val::nil();

        // First drain any already-buffered event
        while (true) {
            snd_seq_event_t* ev = nullptr;
            int rc = snd_seq_event_input(m->seq, &ev);
            if (rc >= 0 && ev) {
                Val d = decode_midi_event(ev);
                if (!d.is_nil()) return d;
                continue;
            }
            break;
        }
        if (timeout_ms == 0) return Val::nil();

        int npfds = snd_seq_poll_descriptors_count(m->seq, POLLIN);
        std::vector<struct pollfd> pfds(static_cast<size_t>(npfds));
        snd_seq_poll_descriptors(m->seq, pfds.data(), static_cast<unsigned int>(npfds), POLLIN);
        int prc = ::poll(pfds.data(), static_cast<nfds_t>(npfds), timeout_ms);
        if (prc <= 0) return Val::nil();

        while (true) {
            snd_seq_event_t* ev = nullptr;
            int rc = snd_seq_event_input(m->seq, &ev);
            if (rc < 0 || !ev) break;
            Val d = decode_midi_event(ev);
            if (!d.is_nil()) return d;
        }
        return Val::nil();
    });
    def("music-midi-close!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_midi(args.at(0), "music-midi-close!")->close();
        return Val::make_void();
    });
}
