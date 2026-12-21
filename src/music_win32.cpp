// src/music_win32.cpp — Native Windows Real-Time Audio (WinMM PCM) & MIDI (WinMM MIDI)
// Extension for LiTorch.
//
// Build (Windows/CMake): `cmake --build build-win --target litorch_music_win32` -> `litorch_music_win32.dll`
// Links:                 winmm.lib (built into Windows SDK — zero external dependencies!)
//
// Provides full FFI parity with `src/music_linux.cpp` and `src/music_macos.cpp` (`music-*` builtins)
// so `packages/music`, `packages/modular`, `packages/analog_synth`, and `packages/eurorack_gui`
// work seamlessly on Linux, macOS, and Windows.

#include "litorch_ffi.hpp"

#include <windows.h>
#include <mmsystem.h>
#include <mmreg.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace litorch_music {

using namespace litorch;

namespace {

// Convert a PyTorch Tensor ([N], [C, N], or [N, C]) into interleaved float32 PCM samples.
std::vector<float> tensor_to_interleaved(const torch::Tensor& input, unsigned int channels) {
    torch::Tensor t = input.detach().cpu().to(torch::kFloat32).contiguous();
    if (t.dim() == 1) {
        int64_t n = t.size(0);
        const float* src = t.data_ptr<float>();
        std::vector<float> out(static_cast<size_t>(n) * channels);
        for (int64_t i = 0; i < n; ++i) {
            float v = src[i];
            for (unsigned int c = 0; c < channels; ++c) {
                out[static_cast<size_t>(i) * channels + c] = v;
            }
        }
        return out;
    }
    if (t.dim() == 2) {
        if (static_cast<unsigned int>(t.size(0)) == channels &&
            static_cast<unsigned int>(t.size(1)) != channels) {
            t = t.transpose(0, 1).contiguous();
        } else if (static_cast<unsigned int>(t.size(0)) == channels &&
                   static_cast<unsigned int>(t.size(1)) == channels) {
            t = t.transpose(0, 1).contiguous();
        } else if (static_cast<unsigned int>(t.size(1)) != channels) {
            throw LispError("music-pcm-out-write!: 2D tensor shape mismatch for " +
                            std::to_string(channels) + " channels");
        }
        int64_t n = t.size(0);
        std::vector<float> out(static_cast<size_t>(n) * channels);
        std::memcpy(out.data(), t.data_ptr<float>(), out.size() * sizeof(float));
        return out;
    }
    throw LispError("music-pcm-out-write!: expected 1D [N] or 2D [C,N]/[N,C] tensor");
}

// Convert float32 [-1, 1] samples to int16 PCM for rock-solid WinMM compatibility across all drivers
std::vector<int16_t> float_to_pcm16(const std::vector<float>& src) {
    std::vector<int16_t> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        float x = std::max(-1.0f, std::min(1.0f, src[i]));
        dst[i] = static_cast<int16_t>(std::lrintf(x * 32767.0f));
    }
    return dst;
}

// ==================== WinMM PCM Output ====================

struct PcmOutStream {
    HWAVEOUT hwo = nullptr;
    unsigned int sample_rate = 48000;
    unsigned int channels = 2;
    unsigned int period_frames = 256;
    bool is_null = false;
    bool is_async = false;
    std::atomic<bool> open_flag{false};
    std::atomic<bool> stop_flag{false};

    static constexpr int kNumBufs = 4;
    std::vector<WAVEHDR> hdrs;
    std::vector<std::vector<int16_t>> bufs;
    HANDLE done_event = nullptr;

    // Async ring queue
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<float> fifo;
    std::thread worker;

    void open(const std::string& device, unsigned int sr, unsigned int ch,
              unsigned int per, bool use_async) {
        sample_rate = sr;
        channels = ch;
        period_frames = std::max(64u, per);
        is_null = (device == "null" || device == "silent");
        is_async = use_async;

        if (!is_null) {
            UINT dev_id = WAVE_MAPPER;
            if (!device.empty() && device != "default") {
                try {
                    dev_id = static_cast<UINT>(std::stoul(device));
                } catch (...) {
                    UINT n = ::waveOutGetNumDevs();
                    for (UINT i = 0; i < n; ++i) {
                        WAVEOUTCAPSA caps{};
                        if (::waveOutGetDevCapsA(i, &caps, sizeof(caps)) == MMSYSERR_NOERROR) {
                            if (device == caps.szPname) { dev_id = i; break; }
                        }
                    }
                }
            }

            WAVEFORMATEX wfx{};
            wfx.wFormatTag = WAVE_FORMAT_PCM;
            wfx.nChannels = static_cast<WORD>(channels);
            wfx.nSamplesPerSec = sample_rate;
            wfx.wBitsPerSample = 16;
            wfx.nBlockAlign = static_cast<WORD>(channels * 2);
            wfx.nAvgBytesPerSec = sample_rate * wfx.nBlockAlign;

            done_event = ::CreateEventA(nullptr, FALSE, FALSE, nullptr);
            MMRESULT res = ::waveOutOpen(&hwo, dev_id, &wfx,
                                         reinterpret_cast<DWORD_PTR>(done_event),
                                         0, CALLBACK_EVENT);
            if (res != MMSYSERR_NOERROR) {
                ::CloseHandle(done_event);
                done_event = nullptr;
                throw LispError("music-pcm-out-open: waveOutOpen failed (code " + std::to_string(res) + ")");
            }

            hdrs.resize(kNumBufs);
            bufs.resize(kNumBufs);
            for (int i = 0; i < kNumBufs; ++i) {
                bufs[i].assign(static_cast<size_t>(period_frames) * channels, 0);
                std::memset(&hdrs[i], 0, sizeof(WAVEHDR));
                hdrs[i].lpData = reinterpret_cast<LPSTR>(bufs[i].data());
                hdrs[i].dwBufferLength = static_cast<DWORD>(bufs[i].size() * sizeof(int16_t));
                hdrs[i].dwFlags = WHDR_DONE;
            }
        }

        open_flag = true;
        stop_flag = false;

        if (is_async && !is_null) {
            worker = std::thread([this]() { async_loop(); });
        }
    }

    void submit_pcm16_block(const int16_t* data, size_t sample_count) {
        if (is_null || !hwo) return;
        size_t offset = 0;
        while (offset < sample_count && !stop_flag) {
            int slot = -1;
            for (int i = 0; i < kNumBufs; ++i) {
                if (hdrs[i].dwFlags & WHDR_DONE) { slot = i; break; }
            }
            if (slot < 0) {
                ::WaitForSingleObject(done_event, 20);
                continue;
            }
            if (hdrs[slot].dwFlags & WHDR_PREPARED) {
                ::waveOutUnprepareHeader(hwo, &hdrs[slot], sizeof(WAVEHDR));
            }
            size_t chunk = std::min(sample_count - offset, bufs[slot].size());
            std::memcpy(bufs[slot].data(), data + offset, chunk * sizeof(int16_t));
            std::memset(&hdrs[slot], 0, sizeof(WAVEHDR));
            hdrs[slot].lpData = reinterpret_cast<LPSTR>(bufs[slot].data());
            hdrs[slot].dwBufferLength = static_cast<DWORD>(chunk * sizeof(int16_t));
            ::waveOutPrepareHeader(hwo, &hdrs[slot], sizeof(WAVEHDR));
            ::waveOutWrite(hwo, &hdrs[slot], sizeof(WAVEHDR));
            offset += chunk;
        }
    }

    void async_loop() {
        size_t block_samples = static_cast<size_t>(period_frames) * channels;
        std::vector<float> tmp_f(block_samples);
        while (!stop_flag) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait_for(lk, std::chrono::milliseconds(10), [&]() {
                    return stop_flag.load() || fifo.size() >= block_samples;
                });
                if (stop_flag) break;
                size_t avail = std::min(fifo.size(), block_samples);
                for (size_t i = 0; i < avail; ++i) {
                    tmp_f[i] = fifo.front();
                    fifo.pop_front();
                }
                for (size_t i = avail; i < block_samples; ++i) tmp_f[i] = 0.0f;
            }
            auto pcm = float_to_pcm16(tmp_f);
            submit_pcm16_block(pcm.data(), pcm.size());
        }
    }

    int64_t write_interleaved(const std::vector<float>& interleaved) {
        if (!open_flag) throw LispError("music-pcm-out-write!: stream is closed");
        int64_t frames = static_cast<int64_t>(interleaved.size() / channels);
        if (is_null) return frames;
        if (is_async) {
            std::lock_guard<std::mutex> lk(mtx);
            fifo.insert(fifo.end(), interleaved.begin(), interleaved.end());
            cv.notify_one();
            return frames;
        }
        auto pcm = float_to_pcm16(interleaved);
        submit_pcm16_block(pcm.data(), pcm.size());
        return frames;
    }

    int64_t queued_frames() {
        std::lock_guard<std::mutex> lk(mtx);
        return static_cast<int64_t>(fifo.size() / std::max(1u, channels));
    }

    void drain() {
        if (!open_flag || is_null) return;
        if (is_async) {
            while (queued_frames() > 0 && !stop_flag) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
        if (hwo) {
            for (int tries = 0; tries < 200; ++tries) {
                bool all_done = true;
                for (auto& h : hdrs) {
                    if (!(h.dwFlags & WHDR_DONE)) { all_done = false; break; }
                }
                if (all_done) break;
                ::WaitForSingleObject(done_event, 10);
            }
        }
    }

    void close() {
        if (!open_flag.exchange(false)) return;
        stop_flag = true;
        cv.notify_all();
        if (worker.joinable()) worker.join();
        if (hwo) {
            ::waveOutReset(hwo);
            for (auto& h : hdrs) {
                if (h.dwFlags & WHDR_PREPARED) {
                    ::waveOutUnprepareHeader(hwo, &h, sizeof(WAVEHDR));
                }
            }
            ::waveOutClose(hwo);
            hwo = nullptr;
        }
        if (done_event) {
            ::CloseHandle(done_event);
            done_event = nullptr;
        }
    }

    ~PcmOutStream() { close(); }
};

// ==================== WinMM PCM Input ====================

struct PcmInStream {
    HWAVEIN hwi = nullptr;
    unsigned int sample_rate = 48000;
    unsigned int channels = 1;
    unsigned int period_frames = 256;
    bool is_null = false;
    std::atomic<bool> open_flag{false};
    HANDLE ready_event = nullptr;

    void open(const std::string& device, unsigned int sr, unsigned int ch, unsigned int per) {
        sample_rate = sr;
        channels = ch;
        period_frames = std::max(64u, per);
        is_null = (device == "null" || device == "silent");

        if (!is_null) {
            UINT dev_id = WAVE_MAPPER;
            if (!device.empty() && device != "default") {
                try { dev_id = static_cast<UINT>(std::stoul(device)); } catch (...) {}
            }
            WAVEFORMATEX wfx{};
            wfx.wFormatTag = WAVE_FORMAT_PCM;
            wfx.nChannels = static_cast<WORD>(channels);
            wfx.nSamplesPerSec = sample_rate;
            wfx.wBitsPerSample = 16;
            wfx.nBlockAlign = static_cast<WORD>(channels * 2);
            wfx.nAvgBytesPerSec = sample_rate * wfx.nBlockAlign;

            ready_event = ::CreateEventA(nullptr, FALSE, FALSE, nullptr);
            MMRESULT res = ::waveInOpen(&hwi, dev_id, &wfx,
                                        reinterpret_cast<DWORD_PTR>(ready_event),
                                        0, CALLBACK_EVENT);
            if (res != MMSYSERR_NOERROR) {
                ::CloseHandle(ready_event);
                ready_event = nullptr;
                throw LispError("music-pcm-in-open: waveInOpen failed (code " + std::to_string(res) + ")");
            }
            ::waveInStart(hwi);
        }
        open_flag = true;
    }

    torch::Tensor read_frames(int64_t frames) {
        if (!open_flag) throw LispError("music-pcm-in-read: stream is closed");
        if (is_null || !hwi) {
            return (channels == 1)
                ? torch::zeros({frames}, torch::kFloat32)
                : torch::zeros({static_cast<int64_t>(channels), frames}, torch::kFloat32);
        }
        std::vector<int16_t> buf(static_cast<size_t>(frames) * channels, 0);
        WAVEHDR hdr{};
        hdr.lpData = reinterpret_cast<LPSTR>(buf.data());
        hdr.dwBufferLength = static_cast<DWORD>(buf.size() * sizeof(int16_t));
        ::waveInPrepareHeader(hwi, &hdr, sizeof(WAVEHDR));
        ::waveInAddBuffer(hwi, &hdr, sizeof(WAVEHDR));
        while (!(hdr.dwFlags & WHDR_DONE) && open_flag) {
            ::WaitForSingleObject(ready_event, 20);
        }
        ::waveInUnprepareHeader(hwi, &hdr, sizeof(WAVEHDR));

        auto t = torch::empty({static_cast<int64_t>(channels), frames}, torch::kFloat32);
        float* dst = t.data_ptr<float>();
        for (int64_t f = 0; f < frames; ++f) {
            for (unsigned int c = 0; c < channels; ++c) {
                dst[static_cast<int64_t>(c) * frames + f] =
                    static_cast<float>(buf[static_cast<size_t>(f) * channels + c]) / 32768.0f;
            }
        }
        return (channels == 1) ? t.squeeze(0) : t;
    }

    void close() {
        if (!open_flag.exchange(false)) return;
        if (hwi) {
            ::waveInReset(hwi);
            ::waveInClose(hwi);
            hwi = nullptr;
        }
        if (ready_event) {
            ::CloseHandle(ready_event);
            ready_event = nullptr;
        }
    }

    ~PcmInStream() { close(); }
};

// ==================== WinMM MIDI ====================

struct MidiPacket {
    std::vector<uint8_t> bytes;
};

struct MidiHandle {
    HMIDIIN hmi = nullptr;
    HMIDIOUT hmo = nullptr;
    int client_id = 0;
    int port_id = 0;
    bool open_flag = false;

    std::mutex mtx;
    std::condition_variable cv_ev;
    std::deque<MidiPacket> queue;

    static void CALLBACK midi_in_proc(HMIDIIN, UINT msg, DWORD_PTR inst, DWORD_PTR p1, DWORD_PTR) {
        auto* self = reinterpret_cast<MidiHandle*>(inst);
        if (!self || msg != MIM_DATA) return;
        uint8_t b0 = static_cast<uint8_t>(p1 & 0xFFu);
        uint8_t b1 = static_cast<uint8_t>((p1 >> 8) & 0xFFu);
        uint8_t b2 = static_cast<uint8_t>((p1 >> 16) & 0xFFu);
        std::lock_guard<std::mutex> lk(self->mtx);
        self->queue.push_back(MidiPacket{{b0, b1, b2}});
        self->cv_ev.notify_one();
    }

    void open(const std::string&, const std::string&, bool want_in, bool want_out) {
        if (want_out && ::midiOutGetNumDevs() > 0) {
            ::midiOutOpen(&hmo, 0, 0, 0, CALLBACK_NULL);
        }
        if (want_in && ::midiInGetNumDevs() > 0) {
            if (::midiInOpen(&hmi, 0, reinterpret_cast<DWORD_PTR>(&midi_in_proc),
                             reinterpret_cast<DWORD_PTR>(this), CALLBACK_FUNCTION) == MMSYSERR_NOERROR) {
                ::midiInStart(hmi);
            }
        }
        open_flag = true;
    }

    void connect_to(int port_idx) {
        if (hmo) { ::midiOutClose(hmo); hmo = nullptr; }
        if (port_idx >= 0 && static_cast<UINT>(port_idx) < ::midiOutGetNumDevs()) {
            ::midiOutOpen(&hmo, static_cast<UINT>(port_idx), 0, 0, CALLBACK_NULL);
        }
    }

    void connect_from(int port_idx) {
        if (hmi) { ::midiInStop(hmi); ::midiInClose(hmi); hmi = nullptr; }
        if (port_idx >= 0 && static_cast<UINT>(port_idx) < ::midiInGetNumDevs()) {
            if (::midiInOpen(&hmi, static_cast<UINT>(port_idx), reinterpret_cast<DWORD_PTR>(&midi_in_proc),
                             reinterpret_cast<DWORD_PTR>(this), CALLBACK_FUNCTION) == MMSYSERR_NOERROR) {
                ::midiInStart(hmi);
            }
        }
    }

    void disconnect_to(int) {
        if (hmo) { ::midiOutClose(hmo); hmo = nullptr; }
    }

    void disconnect_from(int) {
        if (hmi) { ::midiInStop(hmi); ::midiInClose(hmi); hmi = nullptr; }
    }

    void send_bytes(const std::vector<uint8_t>& bytes) {
        if (bytes.empty()) return;
        // Loopback into local queue when no hardware MIDI out is open (supports headless tests)
        if (!hmo) {
            std::lock_guard<std::mutex> lk(mtx);
            queue.push_back(MidiPacket{bytes});
            cv_ev.notify_one();
            return;
        }
        if (bytes.size() <= 3 && bytes[0] != 0xF0) {
            DWORD msg = static_cast<DWORD>(bytes[0]);
            if (bytes.size() >= 2) msg |= (static_cast<DWORD>(bytes[1]) << 8);
            if (bytes.size() >= 3) msg |= (static_cast<DWORD>(bytes[2]) << 16);
            ::midiOutShortMsg(hmo, msg);
        } else {
            MIDIHDR hdr{};
            hdr.lpData = reinterpret_cast<LPSTR>(const_cast<uint8_t*>(bytes.data()));
            hdr.dwBufferLength = static_cast<DWORD>(bytes.size());
            ::midiOutPrepareHeader(hmo, &hdr, sizeof(MIDIHDR));
            ::midiOutLongMsg(hmo, &hdr, sizeof(MIDIHDR));
            ::midiOutUnprepareHeader(hmo, &hdr, sizeof(MIDIHDR));
        }
    }

    void close() {
        open_flag = false;
        cv_ev.notify_all();
        if (hmi) { ::midiInStop(hmi); ::midiInClose(hmi); hmi = nullptr; }
        if (hmo) { ::midiOutClose(hmo); hmo = nullptr; }
    }

    ~MidiHandle() { close(); }
};

Val decode_midi_bytes(const std::vector<uint8_t>& b) {
    if (b.empty()) return Val::nil();
    uint8_t status = b[0];
    if (status == 0xF0) {
        std::vector<Val> sysex;
        sysex.reserve(b.size());
        for (uint8_t x : b) sysex.push_back(Val::make_int(x));
        return vec_to_list({make_symbol("sysex"), vec_to_list(sysex)});
    }
    if (status == 0xF8) return vec_to_list({make_symbol("clock")});
    if (status == 0xFA) return vec_to_list({make_symbol("start")});
    if (status == 0xFB) return vec_to_list({make_symbol("continue")});
    if (status == 0xFC) return vec_to_list({make_symbol("stop")});

    uint8_t kind = status & 0xF0;
    int ch = status & 0x0F;
    uint8_t d1 = (b.size() >= 2) ? (b[1] & 0x7F) : 0;
    uint8_t d2 = (b.size() >= 3) ? (b[2] & 0x7F) : 0;

    switch (kind) {
        case 0x90:
            if (d2 == 0) {
                return vec_to_list({make_symbol("note-off"), Val::make_int(ch), Val::make_int(d1), Val::make_int(0)});
            }
            return vec_to_list({make_symbol("note-on"), Val::make_int(ch), Val::make_int(d1), Val::make_int(d2)});
        case 0x80:
            return vec_to_list({make_symbol("note-off"), Val::make_int(ch), Val::make_int(d1), Val::make_int(d2)});
        case 0xB0:
            return vec_to_list({make_symbol("cc"), Val::make_int(ch), Val::make_int(d1), Val::make_int(d2)});
        case 0xC0:
            return vec_to_list({make_symbol("program-change"), Val::make_int(ch), Val::make_int(d1)});
        case 0xE0: {
            int val14 = static_cast<int>(d1) | (static_cast<int>(d2) << 7);
            return vec_to_list({make_symbol("pitch-bend"), Val::make_int(ch), Val::make_int(val14 - 8192)});
        }
        case 0xD0:
            return vec_to_list({make_symbol("aftertouch"), Val::make_int(ch), Val::make_int(d1)});
        case 0xA0:
            return vec_to_list({make_symbol("poly-pressure"), Val::make_int(ch), Val::make_int(d1), Val::make_int(d2)});
        default:
            return Val::nil();
    }
}

PcmOutStream* unwrap_out(const Val& v, const char* ctx) {
    if (!v.is_pointer() || v.as_pointer()->tag() != "PcmOutStream") {
        throw LispError(std::string(ctx) + ": expected PcmOutStream handle");
    }
    return static_cast<PcmOutStream*>(v.as_pointer()->ptr());
}

PcmInStream* unwrap_in(const Val& v, const char* ctx) {
    if (!v.is_pointer() || v.as_pointer()->tag() != "PcmInStream") {
        throw LispError(std::string(ctx) + ": expected PcmInStream handle");
    }
    return static_cast<PcmInStream*>(v.as_pointer()->ptr());
}

MidiHandle* unwrap_midi(const Val& v, const char* ctx) {
    if (!v.is_pointer() || v.as_pointer()->tag() != "MidiHandle") {
        throw LispError(std::string(ctx) + ": expected MidiHandle handle");
    }
    return static_cast<MidiHandle*>(v.as_pointer()->ptr());
}

}  // namespace
}  // namespace litorch_music

extern "C" LITORCH_EXPORT void litorch_init(litorch::EnvObj* env) {
    using namespace litorch;
    using namespace litorch_music;

    auto def = [&](const char* name, BuiltinFn fn) {
        litorch::ffi::register_raw(env, name, std::move(fn));
    };

    def("music-audio-devices", [](const std::vector<Val>&, EnvObj*) -> Val {
        std::vector<Val> out;
        out.push_back(vec_to_list({make_string("default"), make_string("Duplex"), make_string("Windows WinMM Default Device")}));
        out.push_back(vec_to_list({make_string("null"), make_string("Duplex"), make_string("Silent Headless Test Device")}));
        UINT nout = ::waveOutGetNumDevs();
        for (UINT i = 0; i < nout; ++i) {
            WAVEOUTCAPSA caps{};
            if (::waveOutGetDevCapsA(i, &caps, sizeof(caps)) == MMSYSERR_NOERROR) {
                out.push_back(vec_to_list({make_string(std::to_string(i)), make_string("Output"), make_string(caps.szPname)}));
            }
        }
        UINT nin = ::waveInGetNumDevs();
        for (UINT i = 0; i < nin; ++i) {
            WAVEINCAPSA caps{};
            if (::waveInGetDevCapsA(i, &caps, sizeof(caps)) == MMSYSERR_NOERROR) {
                out.push_back(vec_to_list({make_string(std::to_string(i)), make_string("Input"), make_string(caps.szPname)}));
            }
        }
        return vec_to_list(out);
    });

    def("music-midi-ports", [](const std::vector<Val>&, EnvObj*) -> Val {
        std::vector<Val> out;
        UINT nin = ::midiInGetNumDevs();
        for (UINT i = 0; i < nin; ++i) {
            MIDIINCAPSA caps{};
            if (::midiInGetDevCapsA(i, &caps, sizeof(caps)) == MMSYSERR_NOERROR) {
                out.push_back(vec_to_list({
                    Val::make_int(0), Val::make_int(static_cast<int64_t>(i)),
                    make_string("WinMM MIDI In"), make_string(caps.szPname),
                    Val::make_bool(true), Val::make_bool(false)
                }));
            }
        }
        UINT nout = ::midiOutGetNumDevs();
        for (UINT i = 0; i < nout; ++i) {
            MIDIOUTCAPSA caps{};
            if (::midiOutGetDevCapsA(i, &caps, sizeof(caps)) == MMSYSERR_NOERROR) {
                out.push_back(vec_to_list({
                    Val::make_int(1), Val::make_int(static_cast<int64_t>(i)),
                    make_string("WinMM MIDI Out"), make_string(caps.szPname),
                    Val::make_bool(false), Val::make_bool(true)
                }));
            }
        }
        return vec_to_list(out);
    });

    def("music-pcm-out-open", [](const std::vector<Val>& args, EnvObj*) -> Val {
        std::string dev = (args.size() >= 1 && args[0].is_string()) ? args[0].as_string()->value() : "default";
        unsigned int sr = (args.size() >= 2) ? static_cast<unsigned int>(args[1].as_number()) : 48000;
        unsigned int ch = (args.size() >= 3) ? static_cast<unsigned int>(args[2].as_number()) : 2;
        unsigned int per = (args.size() >= 4) ? static_cast<unsigned int>(args[3].as_number()) : 256;
        bool use_async = (args.size() >= 5) ? args[4].is_truthy() : false;
        auto* s = new PcmOutStream();
        try { s->open(dev, sr, ch, per, use_async); } catch (...) { delete s; throw; }
        return Val::adopt(new PointerObj(s, "PcmOutStream", [](void* p) { delete static_cast<PcmOutStream*>(p); }));
    });
    def("music-pcm-out-write!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* s = unwrap_out(args.at(0), "music-pcm-out-write!");
        if (!args.at(1).is_tensor()) throw LispError("music-pcm-out-write!: expected Tensor");
        auto interleaved = tensor_to_interleaved(args[1].as_tensor()->tensor(), s->channels);
        return Val::make_int(s->write_interleaved(interleaved));
    });
    def("music-pcm-out-queued", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(unwrap_out(args.at(0), "music-pcm-out-queued")->queued_frames());
    });
    def("music-pcm-out-sr", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(unwrap_out(args.at(0), "music-pcm-out-sr")->sample_rate);
    });
    def("music-pcm-out-channels", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(unwrap_out(args.at(0), "music-pcm-out-channels")->channels);
    });
    def("music-pcm-out-period", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(unwrap_out(args.at(0), "music-pcm-out-period")->period_frames);
    });
    def("music-pcm-out-drain!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_out(args.at(0), "music-pcm-out-drain!")->drain();
        return Val::make_void();
    });
    def("music-pcm-out-close!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_out(args.at(0), "music-pcm-out-close!")->close();
        return Val::make_void();
    });

    def("music-pcm-in-open", [](const std::vector<Val>& args, EnvObj*) -> Val {
        std::string dev = (args.size() >= 1 && args[0].is_string()) ? args[0].as_string()->value() : "default";
        unsigned int sr = (args.size() >= 2) ? static_cast<unsigned int>(args[1].as_number()) : 48000;
        unsigned int ch = (args.size() >= 3) ? static_cast<unsigned int>(args[2].as_number()) : 1;
        unsigned int per = (args.size() >= 4) ? static_cast<unsigned int>(args[3].as_number()) : 256;
        auto* s = new PcmInStream();
        try { s->open(dev, sr, ch, per); } catch (...) { delete s; throw; }
        return Val::adopt(new PointerObj(s, "PcmInStream", [](void* p) { delete static_cast<PcmInStream*>(p); }));
    });
    def("music-pcm-in-read", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* s = unwrap_in(args.at(0), "music-pcm-in-read");
        int64_t frames = (args.size() >= 2) ? static_cast<int64_t>(args[1].as_number()) : s->period_frames;
        return make_tensor(s->read_frames(frames));
    });
    def("music-pcm-in-sr", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(unwrap_in(args.at(0), "music-pcm-in-sr")->sample_rate);
    });
    def("music-pcm-in-channels", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(unwrap_in(args.at(0), "music-pcm-in-channels")->channels);
    });
    def("music-pcm-in-close!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_in(args.at(0), "music-pcm-in-close!")->close();
        return Val::make_void();
    });

    def("music-midi-open", [](const std::vector<Val>& args, EnvObj*) -> Val {
        std::string cname = (args.size() >= 1 && args[0].is_string()) ? args[0].as_string()->value() : "LiTorch";
        std::string pname = (args.size() >= 2 && args[1].is_string()) ? args[1].as_string()->value() : "MIDI";
        bool want_in  = (args.size() >= 3) ? args[2].is_truthy() : true;
        bool want_out = (args.size() >= 4) ? args[3].is_truthy() : true;
        auto* m = new MidiHandle();
        try { m->open(cname, pname, want_in, want_out); } catch (...) { delete m; throw; }
        return Val::adopt(new PointerObj(m, "MidiHandle", [](void* p) { delete static_cast<MidiHandle*>(p); }));
    });
    def("music-midi-address", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-address");
        return vec_to_list({Val::make_int(m->client_id), Val::make_int(m->port_id)});
    });
    def("music-midi-connect-to!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-connect-to!");
        int port_idx = (args.size() >= 3) ? static_cast<int>(args[2].as_number()) : static_cast<int>(args.at(1).as_number());
        m->connect_to(port_idx);
        return Val::make_void();
    });
    def("music-midi-connect-from!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-connect-from!");
        int port_idx = (args.size() >= 3) ? static_cast<int>(args[2].as_number()) : static_cast<int>(args.at(1).as_number());
        m->connect_from(port_idx);
        return Val::make_void();
    });
    def("music-midi-disconnect-to!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-disconnect-to!");
        int port_idx = (args.size() >= 3) ? static_cast<int>(args[2].as_number()) : static_cast<int>(args.at(1).as_number());
        m->disconnect_to(port_idx);
        return Val::make_void();
    });
    def("music-midi-disconnect-from!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-disconnect-from!");
        int port_idx = (args.size() >= 3) ? static_cast<int>(args[2].as_number()) : static_cast<int>(args.at(1).as_number());
        m->disconnect_from(port_idx);
        return Val::make_void();
    });
    def("music-midi-note-on!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-note-on!");
        uint8_t ch  = static_cast<uint8_t>(args.at(1).as_int()) & 0x0F;
        uint8_t key = static_cast<uint8_t>(args.at(2).as_int()) & 0x7F;
        uint8_t vel = (args.size() >= 4) ? (static_cast<uint8_t>(args[3].as_int()) & 0x7F) : 100;
        m->send_bytes({static_cast<uint8_t>(0x90 | ch), key, vel});
        return Val::make_void();
    });
    def("music-midi-note-off!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-note-off!");
        uint8_t ch  = static_cast<uint8_t>(args.at(1).as_int()) & 0x0F;
        uint8_t key = static_cast<uint8_t>(args.at(2).as_int()) & 0x7F;
        uint8_t vel = (args.size() >= 4) ? (static_cast<uint8_t>(args[3].as_int()) & 0x7F) : 0;
        m->send_bytes({static_cast<uint8_t>(0x80 | ch), key, vel});
        return Val::make_void();
    });
    def("music-midi-cc!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-cc!");
        uint8_t ch = static_cast<uint8_t>(args.at(1).as_int()) & 0x0F;
        uint8_t cc = static_cast<uint8_t>(args.at(2).as_int()) & 0x7F;
        uint8_t v  = static_cast<uint8_t>(args.at(3).as_int()) & 0x7F;
        m->send_bytes({static_cast<uint8_t>(0xB0 | ch), cc, v});
        return Val::make_void();
    });
    def("music-midi-program-change!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-program-change!");
        uint8_t ch = static_cast<uint8_t>(args.at(1).as_int()) & 0x0F;
        uint8_t pg = static_cast<uint8_t>(args.at(2).as_int()) & 0x7F;
        m->send_bytes({static_cast<uint8_t>(0xC0 | ch), pg});
        return Val::make_void();
    });
    def("music-midi-pitch-bend!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-pitch-bend!");
        uint8_t ch = static_cast<uint8_t>(args.at(1).as_int()) & 0x0F;
        int val14 = std::max(0, std::min(16383, static_cast<int>(args.at(2).as_int()) + 8192));
        m->send_bytes({static_cast<uint8_t>(0xE0 | ch), static_cast<uint8_t>(val14 & 0x7F),
                       static_cast<uint8_t>((val14 >> 7) & 0x7F)});
        return Val::make_void();
    });
    def("music-midi-aftertouch!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-aftertouch!");
        uint8_t ch = static_cast<uint8_t>(args.at(1).as_int()) & 0x0F;
        uint8_t v  = static_cast<uint8_t>(args.at(2).as_int()) & 0x7F;
        m->send_bytes({static_cast<uint8_t>(0xD0 | ch), v});
        return Val::make_void();
    });
    def("music-midi-sysex!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-sysex!");
        auto xs = list_to_vec(args.at(1), "music-midi-sysex!");
        std::vector<uint8_t> raw;
        raw.reserve(xs.size());
        for (const auto& v : xs) raw.push_back(static_cast<uint8_t>(v.as_int() & 0xFF));
        m->send_bytes(raw);
        return Val::make_void();
    });
    def("music-midi-realtime!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-realtime!");
        std::string kind = args.at(1).is_symbol() ? args[1].as_symbol()->name() : args[1].to_display();
        if (kind == "clock")         m->send_bytes({0xF8});
        else if (kind == "start")    m->send_bytes({0xFA});
        else if (kind == "continue") m->send_bytes({0xFB});
        else if (kind == "stop")     m->send_bytes({0xFC});
        else throw LispError("music-midi-realtime!: expected 'clock, 'start, 'stop, or 'continue");
        return Val::make_void();
    });
    def("music-midi-poll", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-poll");
        std::vector<Val> events;
        std::lock_guard<std::mutex> lk(m->mtx);
        while (!m->queue.empty()) {
            Val d = decode_midi_bytes(m->queue.front().bytes);
            m->queue.pop_front();
            if (!d.is_nil()) events.push_back(std::move(d));
        }
        return vec_to_list(events);
    });
    def("music-midi-read", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* m = unwrap_midi(args.at(0), "music-midi-read");
        int timeout_ms = (args.size() >= 2) ? static_cast<int>(args[1].as_number()) : 1000;
        std::unique_lock<std::mutex> lk(m->mtx);
        if (m->queue.empty() && timeout_ms > 0) {
            m->cv_ev.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() {
                return !m->open_flag || !m->queue.empty();
            });
        }
        while (!m->queue.empty()) {
            Val d = decode_midi_bytes(m->queue.front().bytes);
            m->queue.pop_front();
            if (!d.is_nil()) return d;
        }
        return Val::nil();
    });
    def("music-midi-close!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_midi(args.at(0), "music-midi-close!")->close();
        return Val::make_void();
    });
}
