// src/music_macos.cpp — Native macOS Real-Time Audio (CoreAudio) & MIDI (CoreMIDI)
// Extension for LiTorch.
//
// Build (macOS): `make music` -> `build/liblitorch_music_macos.so`
// Links:         -framework AudioToolbox -framework CoreAudio -framework CoreMIDI -framework CoreFoundation
//
// Provides full FFI parity with `src/music_linux.cpp` (`music-*` builtins) so `lib/music.scm`,
// `lib/modular.scm`, and `lib/eurorack_gui.scm` work seamlessly on macOS and Linux.

#include "litorch_ffi.hpp"

#include <AudioToolbox/AudioToolbox.h>
#include <CoreAudio/CoreAudio.h>
#include <CoreFoundation/CoreFoundation.h>
#include <CoreMIDI/CoreMIDI.h>
#ifdef nil
#undef nil
#endif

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

std::string cfstring_to_std(CFStringRef s) {
    if (!s) return "";
    CFIndex len = CFStringGetLength(s);
    CFIndex max_sz = CFStringGetMaximumSizeForEncoding(len, kCFStringEncodingUTF8) + 1;
    std::string out(static_cast<size_t>(max_sz), '\0');
    if (CFStringGetCString(s, out.data(), max_sz, kCFStringEncodingUTF8)) {
        out.resize(std::strlen(out.c_str()));
        return out;
    }
    return "";
}

std::string midi_object_name(MIDIObjectRef obj) {
    CFStringRef cf = nullptr;
    if (MIDIObjectGetStringProperty(obj, kMIDIPropertyDisplayName, &cf) == noErr && cf) {
        std::string s = cfstring_to_std(cf);
        CFRelease(cf);
        if (!s.empty()) return s;
    }
    if (MIDIObjectGetStringProperty(obj, kMIDIPropertyName, &cf) == noErr && cf) {
        std::string s = cfstring_to_std(cf);
        CFRelease(cf);
        return s;
    }
    return "MIDI Device";
}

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
        } else if (static_cast<unsigned int>(t.size(1)) != channels) {
            if (t.size(0) == 1) {
                t = t.squeeze(0);
                return tensor_to_interleaved(t, channels);
            }
            if (static_cast<unsigned int>(t.size(0)) == channels) {
                t = t.transpose(0, 1).contiguous();
            } else {
                throw LispError("music-pcm-out-write!: tensor channel dim does not match stream channels (" +
                                std::to_string(channels) + ")");
            }
        }
        int64_t frames = t.size(0);
        const float* src = t.data_ptr<float>();
        return std::vector<float>(src, src + frames * channels);
    }
    throw LispError("music-pcm-out-write!: expected 1D or 2D tensor, got " + std::to_string(t.dim()) + "D");
}

// ==================== CoreAudio PCM Output (AudioQueue) ====================

struct PcmOutStream {
    AudioQueueRef queue = nullptr;
    AudioQueueBufferRef buffers[3] = {nullptr, nullptr, nullptr};
    unsigned int sample_rate = 48000;
    unsigned int channels = 2;
    unsigned int period_frames = 256;
    bool is_null = false;
    bool is_async = false;
    std::atomic<bool> open_flag{false};

    std::mutex mtx;
    std::condition_variable cv_space;
    std::deque<float> ring;
    size_t max_ring_samples = 48000 * 2 * 2;

    static void aq_output_cb(void* user_data, AudioQueueRef aq, AudioQueueBufferRef buf) {
        auto* self = static_cast<PcmOutStream*>(user_data);
        size_t need_samples = static_cast<size_t>(self->period_frames) * self->channels;
        float* dst = static_cast<float*>(buf->mAudioData);

        {
            std::lock_guard<std::mutex> lk(self->mtx);
            size_t avail = std::min(need_samples, self->ring.size());
            for (size_t i = 0; i < avail; ++i) {
                dst[i] = self->ring.front();
                self->ring.pop_front();
            }
            for (size_t i = avail; i < need_samples; ++i) {
                dst[i] = 0.0f;
            }
        }
        self->cv_space.notify_all();
        buf->mAudioDataByteSize = static_cast<UInt32>(need_samples * sizeof(float));
        if (self->open_flag.load()) {
            AudioQueueEnqueueBuffer(aq, buf, 0, nullptr);
        }
    }

    void open(const std::string& device, unsigned int sr, unsigned int ch,
              unsigned int period, bool async_mode) {
        sample_rate = sr;
        channels = ch;
        period_frames = std::max(64u, period);
        is_async = async_mode;
        is_null = (device == "null");
        max_ring_samples = static_cast<size_t>(sample_rate) * channels * 2;

        if (is_null) {
            open_flag.store(true);
            return;
        }

        AudioStreamBasicDescription fmt{};
        fmt.mSampleRate       = static_cast<Float64>(sample_rate);
        fmt.mFormatID         = kAudioFormatLinearPCM;
        fmt.mFormatFlags      = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
        fmt.mFramesPerPacket  = 1;
        fmt.mChannelsPerFrame = channels;
        fmt.mBitsPerChannel   = 32;
        fmt.mBytesPerFrame    = channels * sizeof(float);
        fmt.mBytesPerPacket   = fmt.mBytesPerFrame;

        OSStatus st = AudioQueueNewOutput(&fmt, aq_output_cb, this, nullptr, nullptr, 0, &queue);
        if (st != noErr || !queue) {
            throw LispError("music-pcm-out-open: AudioQueueNewOutput failed (OSStatus " +
                            std::to_string(static_cast<int>(st)) + ")");
        }

        // Optional specific device selection by CoreAudio UID string
        if (!device.empty() && device != "default" && device != "coreaudio") {
            CFStringRef uid = CFStringCreateWithCString(kCFAllocatorDefault, device.c_str(), kCFStringEncodingUTF8);
            if (uid) {
                AudioQueueSetProperty(queue, kAudioQueueProperty_CurrentDevice, &uid, sizeof(uid));
                CFRelease(uid);
            }
        }

        UInt32 buf_bytes = period_frames * channels * sizeof(float);
        open_flag.store(true);
        for (int i = 0; i < 3; ++i) {
            st = AudioQueueAllocateBuffer(queue, buf_bytes, &buffers[i]);
            if (st != noErr) {
                close();
                throw LispError("music-pcm-out-open: AudioQueueAllocateBuffer failed");
            }
            std::memset(buffers[i]->mAudioData, 0, buf_bytes);
            buffers[i]->mAudioDataByteSize = buf_bytes;
            AudioQueueEnqueueBuffer(queue, buffers[i], 0, nullptr);
        }
        st = AudioQueueStart(queue, nullptr);
        if (st != noErr) {
            close();
            throw LispError("music-pcm-out-open: AudioQueueStart failed (OSStatus " +
                            std::to_string(static_cast<int>(st)) + ")");
        }
    }

    int64_t write_interleaved(const std::vector<float>& samples) {
        if (!open_flag.load()) throw LispError("music-pcm-out-write!: stream is closed");
        int64_t frames = static_cast<int64_t>(samples.size() / channels);
        if (is_null) return frames;

        std::unique_lock<std::mutex> lk(mtx);
        if (!is_async) {
            // Back-pressure so synchronous callers pace to audio clock cleanly
            size_t low_water = static_cast<size_t>(period_frames) * channels * 4;
            cv_space.wait(lk, [&]() { return !open_flag.load() || ring.size() <= low_water; });
        } else if (ring.size() + samples.size() > max_ring_samples) {
            size_t drop = (ring.size() + samples.size()) - max_ring_samples;
            drop = std::min(drop, ring.size());
            ring.erase(ring.begin(), ring.begin() + static_cast<std::ptrdiff_t>(drop));
        }
        ring.insert(ring.end(), samples.begin(), samples.end());
        return frames;
    }

    int64_t queued_frames() {
        std::lock_guard<std::mutex> lk(mtx);
        return static_cast<int64_t>(ring.size() / channels);
    }

    void drain() {
        if (!open_flag.load() || is_null) return;
        std::unique_lock<std::mutex> lk(mtx);
        cv_space.wait_for(lk, std::chrono::seconds(5), [&]() { return !open_flag.load() || ring.empty(); });
    }

    void close() {
        open_flag.store(false);
        cv_space.notify_all();
        if (queue) {
            AudioQueueStop(queue, true);
            AudioQueueDispose(queue, true);
            queue = nullptr;
        }
        std::lock_guard<std::mutex> lk(mtx);
        ring.clear();
    }

    ~PcmOutStream() { close(); }
};

// ==================== CoreAudio PCM Input (AudioQueue) ====================

struct PcmInStream {
    AudioQueueRef queue = nullptr;
    AudioQueueBufferRef buffers[3] = {nullptr, nullptr, nullptr};
    unsigned int sample_rate = 48000;
    unsigned int channels = 1;
    unsigned int period_frames = 256;
    bool is_null = false;
    std::atomic<bool> open_flag{false};

    std::mutex mtx;
    std::condition_variable cv_data;
    std::deque<float> ring;
    size_t max_ring_samples = 48000 * 2 * 4;

    static void aq_input_cb(void* user_data, AudioQueueRef aq, AudioQueueBufferRef buf,
                            const AudioTimeStamp*, UInt32, const AudioStreamPacketDescription*) {
        auto* self = static_cast<PcmInStream*>(user_data);
        size_t n_samples = buf->mAudioDataByteSize / sizeof(float);
        const float* src = static_cast<const float*>(buf->mAudioData);
        {
            std::lock_guard<std::mutex> lk(self->mtx);
            self->ring.insert(self->ring.end(), src, src + n_samples);
            if (self->ring.size() > self->max_ring_samples) {
                size_t drop = self->ring.size() - self->max_ring_samples;
                self->ring.erase(self->ring.begin(), self->ring.begin() + static_cast<std::ptrdiff_t>(drop));
            }
        }
        self->cv_data.notify_all();
        if (self->open_flag.load()) {
            AudioQueueEnqueueBuffer(aq, buf, 0, nullptr);
        }
    }

    void open(const std::string& device, unsigned int sr, unsigned int ch, unsigned int period) {
        sample_rate = sr;
        channels = ch;
        period_frames = std::max(64u, period);
        is_null = (device == "null");
        max_ring_samples = static_cast<size_t>(sample_rate) * channels * 4;

        if (is_null) {
            open_flag.store(true);
            return;
        }

        AudioStreamBasicDescription fmt{};
        fmt.mSampleRate       = static_cast<Float64>(sample_rate);
        fmt.mFormatID         = kAudioFormatLinearPCM;
        fmt.mFormatFlags      = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
        fmt.mFramesPerPacket  = 1;
        fmt.mChannelsPerFrame = channels;
        fmt.mBitsPerChannel   = 32;
        fmt.mBytesPerFrame    = channels * sizeof(float);
        fmt.mBytesPerPacket   = fmt.mBytesPerFrame;

        OSStatus st = AudioQueueNewInput(&fmt, aq_input_cb, this, nullptr, nullptr, 0, &queue);
        if (st != noErr || !queue) {
            throw LispError("music-pcm-in-open: AudioQueueNewInput failed (OSStatus " +
                            std::to_string(static_cast<int>(st)) + ")");
        }

        if (!device.empty() && device != "default" && device != "coreaudio") {
            CFStringRef uid = CFStringCreateWithCString(kCFAllocatorDefault, device.c_str(), kCFStringEncodingUTF8);
            if (uid) {
                AudioQueueSetProperty(queue, kAudioQueueProperty_CurrentDevice, &uid, sizeof(uid));
                CFRelease(uid);
            }
        }

        UInt32 buf_bytes = period_frames * channels * sizeof(float);
        open_flag.store(true);
        for (int i = 0; i < 3; ++i) {
            st = AudioQueueAllocateBuffer(queue, buf_bytes, &buffers[i]);
            if (st != noErr) {
                close();
                throw LispError("music-pcm-in-open: AudioQueueAllocateBuffer failed");
            }
            AudioQueueEnqueueBuffer(queue, buffers[i], 0, nullptr);
        }
        st = AudioQueueStart(queue, nullptr);
        if (st != noErr) {
            close();
            throw LispError("music-pcm-in-open: AudioQueueStart failed");
        }
    }

    torch::Tensor read_frames(int64_t frames) {
        if (!open_flag.load()) throw LispError("music-pcm-in-read: stream is closed");
        if (is_null) {
            return (channels == 1)
                ? torch::zeros({frames}, torch::kFloat32)
                : torch::zeros({static_cast<int64_t>(channels), frames}, torch::kFloat32);
        }
        size_t need = static_cast<size_t>(frames) * channels;
        std::vector<float> tmp(need, 0.0f);
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv_data.wait_for(lk, std::chrono::seconds(5), [&]() {
                return !open_flag.load() || ring.size() >= need;
            });
            size_t avail = std::min(need, ring.size());
            for (size_t i = 0; i < avail; ++i) {
                tmp[i] = ring.front();
                ring.pop_front();
            }
        }
        if (channels == 1) {
            return torch::from_blob(tmp.data(), {frames}, torch::kFloat32).clone();
        }
        auto t = torch::from_blob(tmp.data(), {frames, static_cast<int64_t>(channels)}, torch::kFloat32);
        return t.transpose(0, 1).contiguous().clone();
    }

    void close() {
        open_flag.store(false);
        cv_data.notify_all();
        if (queue) {
            AudioQueueStop(queue, true);
            AudioQueueDispose(queue, true);
            queue = nullptr;
        }
        std::lock_guard<std::mutex> lk(mtx);
        ring.clear();
    }

    ~PcmInStream() { close(); }
};

// ==================== CoreMIDI Port ====================

struct RawMidiMsg {
    std::vector<uint8_t> bytes;
};

struct MidiHandle {
    MIDIClientRef client = 0;
    MIDIPortRef out_port = 0;
    MIDIPortRef in_port = 0;
    MIDIEndpointRef vsrc = 0;   // Virtual MIDI source (DAWs can receive from LiTorch)
    MIDIEndpointRef vdst = 0;   // Virtual MIDI destination (DAWs can send to LiTorch)
    std::vector<MIDIEndpointRef> connected_dests;
    std::vector<MIDIEndpointRef> connected_srcs;
    int client_id = 0;
    int port_id = 0;
    bool open_flag = false;

    std::mutex mtx;
    std::condition_variable cv_ev;
    std::deque<RawMidiMsg> queue;

    static void midi_read_proc(const MIDIPacketList* pktlist, void* read_ref_con, void*) {
        auto* self = static_cast<MidiHandle*>(read_ref_con);
        if (!self || !pktlist) return;
        const MIDIPacket* pkt = &pktlist->packet[0];
        std::lock_guard<std::mutex> lk(self->mtx);
        for (UInt32 i = 0; i < pktlist->numPackets; ++i) {
            if (pkt->length > 0) {
                RawMidiMsg msg;
                msg.bytes.assign(pkt->data, pkt->data + pkt->length);
                self->queue.push_back(std::move(msg));
            }
            pkt = MIDIPacketNext(pkt);
        }
        self->cv_ev.notify_all();
    }

    void open(const std::string& client_name, const std::string& port_name, bool want_in, bool want_out) {
        CFStringRef cname = CFStringCreateWithCString(kCFAllocatorDefault, client_name.c_str(), kCFStringEncodingUTF8);
        OSStatus st = MIDIClientCreate(cname, nullptr, nullptr, &client);
        CFRelease(cname);
        if (st != noErr) {
            throw LispError("music-midi-open: MIDIClientCreate failed (OSStatus " +
                            std::to_string(static_cast<int>(st)) + ")");
        }
        if (want_out) {
            CFStringRef pname = CFStringCreateWithCString(kCFAllocatorDefault, (port_name + " Out").c_str(), kCFStringEncodingUTF8);
            MIDIOutputPortCreate(client, pname, &out_port);
            MIDISourceCreate(client, pname, &vsrc);
            CFRelease(pname);
        }
        if (want_in) {
            CFStringRef pname = CFStringCreateWithCString(kCFAllocatorDefault, (port_name + " In").c_str(), kCFStringEncodingUTF8);
            MIDIInputPortCreate(client, pname, midi_read_proc, this, &in_port);
            MIDIDestinationCreate(client, pname, midi_read_proc, this, &vdst);
            CFRelease(pname);
        }
        client_id = static_cast<int>(client & 0xFFFF);
        port_id = 0;
        open_flag = true;
    }

    void send_bytes(const std::vector<uint8_t>& bytes) {
        if (!open_flag || bytes.empty()) return;
        std::vector<uint8_t> pkt_buf(sizeof(MIDIPacketList) + bytes.size() + 64);
        auto* list = reinterpret_cast<MIDIPacketList*>(pkt_buf.data());
        MIDIPacket* pkt = MIDIPacketListInit(list);
        MIDIPacketListAdd(list, pkt_buf.size(), pkt, 0, bytes.size(), bytes.data());
        if (vsrc) {
            MIDIReceived(vsrc, list);
        }
        if (out_port) {
            for (MIDIEndpointRef dest : connected_dests) {
                MIDISend(out_port, dest, list);
            }
        }
    }

    void connect_to(int dest_idx) {
        ItemCount n = MIDIGetNumberOfDestinations();
        if (dest_idx < 0 || static_cast<ItemCount>(dest_idx) >= n) {
            throw LispError("music-midi-connect-to!: destination index out of range");
        }
        MIDIEndpointRef dest = MIDIGetDestination(static_cast<ItemCount>(dest_idx));
        if (std::find(connected_dests.begin(), connected_dests.end(), dest) == connected_dests.end()) {
            connected_dests.push_back(dest);
        }
    }

    void connect_from(int src_idx) {
        ItemCount n = MIDIGetNumberOfSources();
        if (src_idx < 0 || static_cast<ItemCount>(src_idx) >= n) {
            throw LispError("music-midi-connect-from!: source index out of range");
        }
        MIDIEndpointRef src = MIDIGetSource(static_cast<ItemCount>(src_idx));
        if (in_port) {
            MIDIPortConnectSource(in_port, src, nullptr);
            if (std::find(connected_srcs.begin(), connected_srcs.end(), src) == connected_srcs.end()) {
                connected_srcs.push_back(src);
            }
        }
    }

    void disconnect_to(int dest_idx) {
        ItemCount n = MIDIGetNumberOfDestinations();
        if (dest_idx >= 0 && static_cast<ItemCount>(dest_idx) < n) {
            MIDIEndpointRef dest = MIDIGetDestination(static_cast<ItemCount>(dest_idx));
            connected_dests.erase(std::remove(connected_dests.begin(), connected_dests.end(), dest),
                                  connected_dests.end());
        }
    }

    void disconnect_from(int src_idx) {
        ItemCount n = MIDIGetNumberOfSources();
        if (src_idx >= 0 && static_cast<ItemCount>(src_idx) < n) {
            MIDIEndpointRef src = MIDIGetSource(static_cast<ItemCount>(src_idx));
            if (in_port) MIDIPortDisconnectSource(in_port, src);
            connected_srcs.erase(std::remove(connected_srcs.begin(), connected_srcs.end(), src),
                                 connected_srcs.end());
        }
    }

    void close() {
        open_flag = false;
        cv_ev.notify_all();
        if (in_port) {
            for (MIDIEndpointRef src : connected_srcs) MIDIPortDisconnectSource(in_port, src);
            MIDIPortDispose(in_port);
            in_port = 0;
        }
        if (out_port) { MIDIPortDispose(out_port); out_port = 0; }
        if (vsrc) { MIDIEndpointDispose(vsrc); vsrc = 0; }
        if (vdst) { MIDIEndpointDispose(vdst); vdst = 0; }
        if (client) { MIDIClientDispose(client); client = 0; }
        connected_dests.clear();
        connected_srcs.clear();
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

extern "C" void litorch_init(litorch::EnvObj* env) {
    using namespace litorch;
    using namespace litorch_music;

    auto def = [&](const char* name, BuiltinFn fn) {
        litorch::ffi::register_raw(env, name, std::move(fn));
    };

    // ==================== Device & Port Discovery ====================

    def("music-audio-devices", [](const std::vector<Val>&, EnvObj*) -> Val {
        std::vector<Val> out;
        out.push_back(vec_to_list({make_string("default"), make_string("Duplex"), make_string("macOS CoreAudio Default Device")}));
        out.push_back(vec_to_list({make_string("null"), make_string("Duplex"), make_string("Silent Headless Test Device")}));

        AudioObjectPropertyAddress prop{kAudioHardwarePropertyDevices, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
        UInt32 data_sz = 0;
        if (AudioObjectGetPropertyDataSize(kAudioObjectSystemObject, &prop, 0, nullptr, &data_sz) == noErr && data_sz > 0) {
            size_t count = data_sz / sizeof(AudioDeviceID);
            std::vector<AudioDeviceID> devs(count);
            if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &prop, 0, nullptr, &data_sz, devs.data()) == noErr) {
                for (AudioDeviceID dev : devs) {
                    CFStringRef cf_name = nullptr;
                    CFStringRef cf_uid  = nullptr;
                    UInt32 sz = sizeof(CFStringRef);
                    AudioObjectPropertyAddress pname{kAudioDevicePropertyDeviceNameCFString, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
                    AudioObjectPropertyAddress puid{kAudioDevicePropertyDeviceUID, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
                    AudioObjectGetPropertyData(dev, &pname, 0, nullptr, &sz, &cf_name);
                    sz = sizeof(CFStringRef);
                    AudioObjectGetPropertyData(dev, &puid, 0, nullptr, &sz, &cf_uid);
                    std::string name = cfstring_to_std(cf_name);
                    std::string uid  = cfstring_to_std(cf_uid);
                    if (cf_name) CFRelease(cf_name);
                    if (cf_uid) CFRelease(cf_uid);

                    AudioObjectPropertyAddress pin{kAudioDevicePropertyStreamConfiguration, kAudioDevicePropertyScopeInput, kAudioObjectPropertyElementMain};
                    AudioObjectPropertyAddress pout{kAudioDevicePropertyStreamConfiguration, kAudioDevicePropertyScopeOutput, kAudioObjectPropertyElementMain};
                    UInt32 in_sz = 0, out_sz = 0;
                    AudioObjectGetPropertyDataSize(dev, &pin, 0, nullptr, &in_sz);
                    AudioObjectGetPropertyDataSize(dev, &pout, 0, nullptr, &out_sz);
                    bool has_in = in_sz > sizeof(AudioBufferList);
                    bool has_out = out_sz > sizeof(AudioBufferList);
                    std::string dir = (has_in && has_out) ? "Duplex" : (has_out ? "Output" : "Input");
                    out.push_back(vec_to_list({make_string(uid.empty() ? name : uid), make_string(dir), make_string(name)}));
                }
            }
        }
        return vec_to_list(out);
    });

    def("music-midi-ports", [](const std::vector<Val>&, EnvObj*) -> Val {
        std::vector<Val> out;
        ItemCount nsrc = MIDIGetNumberOfSources();
        for (ItemCount i = 0; i < nsrc; ++i) {
            MIDIEndpointRef ep = MIDIGetSource(i);
            std::string nm = midi_object_name(ep);
            out.push_back(vec_to_list({
                Val::make_int(0), Val::make_int(static_cast<int64_t>(i)),
                make_string("CoreMIDI Source"), make_string(nm),
                Val::make_bool(true), Val::make_bool(false)
            }));
        }
        ItemCount ndst = MIDIGetNumberOfDestinations();
        for (ItemCount i = 0; i < ndst; ++i) {
            MIDIEndpointRef ep = MIDIGetDestination(i);
            std::string nm = midi_object_name(ep);
            out.push_back(vec_to_list({
                Val::make_int(1), Val::make_int(static_cast<int64_t>(i)),
                make_string("CoreMIDI Dest"), make_string(nm),
                Val::make_bool(false), Val::make_bool(true)
            }));
        }
        return vec_to_list(out);
    });

    // ==================== CoreAudio PCM Output ====================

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

    // ==================== CoreAudio PCM Input ====================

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

    // ==================== CoreMIDI ====================

    def("music-midi-open", [](const std::vector<Val>& args, EnvObj*) -> Val {
        std::string cname = (args.size() >= 1 && args[0].is_string()) ? args[0].as_string()->value() : "LiTorch";
        std::string pname = (args.size() >= 2 && args[1].is_string()) ? args[1].as_string()->value() : "MIDI";
        bool want_in  = (args.size() >= 3) ? args[2].is_truthy() : true;
        bool want_out = (args.size() >= 4) ? args[3].is_truthy() : true;
        auto* m = new MidiHandle();
        try {
            m->open(cname, pname, want_in, want_out);
        } catch (...) {
            delete m;
            throw;
        }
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
