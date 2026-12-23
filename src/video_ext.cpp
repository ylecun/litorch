// src/video_ext.cpp — Native C++17 V4L2 Live Camera + FFmpeg Video Reader/Writer Extension
//
// Provides:
//   1. Linux V4L2 (Video4Linux2) low-latency DMA/mmap camera capture:
//      - Auto-discovers /dev/video* capture devices & enumerates formats/sizes/FPS
//      - Background capture thread with latest-frame ring buffer (zero stale lag)
//      - Fast C++17 pixel decoders: NV12, YU12/I420, YV12, YUYV, YVYU, UYVY,
//        MJPG (libjpeg with automatic DHT Huffman table injection), RGB24, BGR24, GREY
//      - Hardware camera controls (exposure, gain, brightness, contrast, focus, WB, ...)
//      - Direct PyTorch Tensor output: [H, W, 3] uint8 or [3, H, W] float32 in [0, 1]
//   2. Native FFmpeg (libavformat / libavcodec / libswscale) video file & stream I/O:
//      - FFmpegReader: decode MP4/MKV/AVI/WebM/MOV/GIF or RTSP/HTTP streams directly
//        into PyTorch Tensors (single frame or stacked 4D [T, C, H, W] / [T, H, W, C]),
//        with on-the-fly swscale resizing and accurate timestamp seeking
//      - FFmpegWriter: encode PyTorch Tensor frames directly to MP4 (H.264/MPEG4)/MKV/AVI
//
// Build:       `make video` -> `build/liblitorch_video.so`
// Install SDK: `bash scripts/setup_ffmpeg.sh`

#include "litorch_ffi.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef LITORCH_WITH_V4L2
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#ifdef LITORCH_WITH_LIBJPEG
#include <jpeglib.h>
#include <setjmp.h>
#endif

#ifdef LITORCH_WITH_FFMPEG
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libswscale/swscale.h>
}
#endif

namespace litorch_video {

using namespace litorch;

namespace {

// ==================== Common Helpers ====================

std::string sym_or_str(const Val& v, const char* ctx) {
    if (v.is_symbol()) return v.as_symbol()->name();
    if (v.is_string()) return v.as_string()->value();
    throw LispError(std::string(ctx) + ": expected symbol or string");
}

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string to_upper(std::string s) {
    for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

Val make_list(const std::vector<Val>& items) {
    Val res = Val::nil();
    for (auto it = items.rbegin(); it != items.rend(); ++it) {
        res = make_cons(*it, res);
    }
    return res;
}

inline uint8_t clamp_u8(int v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

// Convert contiguous RGB24 [H, W, 3] buffer into requested PyTorch Tensor layout/dtype.
// layout: "hwc" -> [H, W, 3], "chw" -> [3, H, W]
// dtype:  "uint8" -> 0..255,  "float32" -> [0.0, 1.0]
torch::Tensor rgb24_to_tensor(const uint8_t* rgb, int h, int w,
                              const std::string& layout, const std::string& dtype) {
    torch::Tensor t = torch::empty({h, w, 3}, torch::kUInt8);
    std::memcpy(t.data_ptr<uint8_t>(), rgb, static_cast<size_t>(h) * w * 3);
    if (layout == "chw") {
        t = t.permute({2, 0, 1}).contiguous();
    }
    if (dtype == "float32" || dtype == "float") {
        t = t.to(torch::kFloat32).div_(255.0f);
    }
    return t;
}

// Fast BT.601 YUV -> RGB integer helper
inline void yuv_to_rgb(int y, int u, int v, uint8_t* dst) {
    int c = y - 16;
    int d = u - 128;
    int e = v - 128;
    if (c < 0) c = 0;
    int r = (298 * c + 409 * e + 128) >> 8;
    int g = (298 * c - 100 * d - 208 * e + 128) >> 8;
    int b = (298 * c + 516 * d + 128) >> 8;
    dst[0] = clamp_u8(r);
    dst[1] = clamp_u8(g);
    dst[2] = clamp_u8(b);
}

void decode_nv12(const uint8_t* src, size_t len, int w, int h, uint8_t* dst) {
    size_t y_size = static_cast<size_t>(w) * h;
    if (len < y_size + y_size / 2) return;
    const uint8_t* y_plane = src;
    const uint8_t* uv_plane = src + y_size;
    for (int y = 0; y < h; ++y) {
        const uint8_t* y_row = y_plane + static_cast<size_t>(y) * w;
        const uint8_t* uv_row = uv_plane + static_cast<size_t>(y / 2) * w;
        uint8_t* out_row = dst + static_cast<size_t>(y) * w * 3;
        for (int x = 0; x < w; ++x) {
            int uv_idx = (x & ~1);
            yuv_to_rgb(y_row[x], uv_row[uv_idx], uv_row[uv_idx + 1], out_row + x * 3);
        }
    }
}

void decode_yu12(const uint8_t* src, size_t len, int w, int h, bool swap_uv, uint8_t* dst) {
    size_t y_size = static_cast<size_t>(w) * h;
    size_t c_size = y_size / 4;
    if (len < y_size + 2 * c_size) return;
    const uint8_t* y_plane = src;
    const uint8_t* u_plane = swap_uv ? (src + y_size + c_size) : (src + y_size);
    const uint8_t* v_plane = swap_uv ? (src + y_size) : (src + y_size + c_size);
    int cw = w / 2;
    for (int y = 0; y < h; ++y) {
        const uint8_t* y_row = y_plane + static_cast<size_t>(y) * w;
        const uint8_t* u_row = u_plane + static_cast<size_t>(y / 2) * cw;
        const uint8_t* v_row = v_plane + static_cast<size_t>(y / 2) * cw;
        uint8_t* out_row = dst + static_cast<size_t>(y) * w * 3;
        for (int x = 0; x < w; ++x) {
            yuv_to_rgb(y_row[x], u_row[x / 2], v_row[x / 2], out_row + x * 3);
        }
    }
}

void decode_yuyv(const uint8_t* src, size_t len, int w, int h, bool yvyu, uint8_t* dst) {
    size_t need = static_cast<size_t>(w) * h * 2;
    if (len < need) return;
    int pairs = (w * h) / 2;
    for (int i = 0; i < pairs; ++i) {
        int y0 = src[4 * i + 0];
        int c1 = src[4 * i + 1];
        int y1 = src[4 * i + 2];
        int c2 = src[4 * i + 3];
        int u = yvyu ? c2 : c1;
        int v = yvyu ? c1 : c2;
        yuv_to_rgb(y0, u, v, dst + 6 * i + 0);
        yuv_to_rgb(y1, u, v, dst + 6 * i + 3);
    }
}

void decode_uyvy(const uint8_t* src, size_t len, int w, int h, uint8_t* dst) {
    size_t need = static_cast<size_t>(w) * h * 2;
    if (len < need) return;
    int pairs = (w * h) / 2;
    for (int i = 0; i < pairs; ++i) {
        int u  = src[4 * i + 0];
        int y0 = src[4 * i + 1];
        int v  = src[4 * i + 2];
        int y1 = src[4 * i + 3];
        yuv_to_rgb(y0, u, v, dst + 6 * i + 0);
        yuv_to_rgb(y1, u, v, dst + 6 * i + 3);
    }
}

#ifdef LITORCH_WITH_LIBJPEG
struct JpegErrMgr {
    jpeg_error_mgr pub;
    jmp_buf setjmp_buf;
};

static void jpeg_error_exit_cb(j_common_ptr cinfo) {
    auto* err = reinterpret_cast<JpegErrMgr*>(cinfo->err);
    longjmp(err->setjmp_buf, 1);
}

// Standard JPEG Huffman tables (Annex K) for USB UVC MJPEG frames that omit DHT
static void install_standard_mjpeg_huffman(j_decompress_ptr cinfo) {
    static const UINT8 bits_dc_lum[17] = {0,0,1,5,1,1,1,1,1,1,0,0,0,0,0,0,0};
    static const UINT8 val_dc_lum[] = {0,1,2,3,4,5,6,7,8,9,10,11};
    static const UINT8 bits_dc_chr[17] = {0,0,3,1,1,1,1,1,1,1,1,1,0,0,0,0,0};
    static const UINT8 val_dc_chr[] = {0,1,2,3,4,5,6,7,8,9,10,11};
    static const UINT8 bits_ac_lum[17] = {0,0,2,1,3,3,2,4,3,5,5,4,4,0,0,1,0x7d};
    static const UINT8 val_ac_lum[] = {
        0x01,0x02,0x03,0x00,0x04,0x11,0x05,0x12,0x21,0x31,0x41,0x06,0x13,0x51,0x61,0x07,
        0x22,0x71,0x14,0x32,0x81,0x91,0xa1,0x08,0x23,0x42,0xb1,0xc1,0x15,0x52,0xd1,0xf0,
        0x24,0x33,0x62,0x72,0x82,0x09,0x0a,0x16,0x17,0x18,0x19,0x1a,0x25,0x26,0x27,0x28,
        0x29,0x2a,0x34,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,0x49,
        0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,0x69,
        0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x83,0x84,0x85,0x86,0x87,0x88,0x89,
        0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,0xa6,0xa7,
        0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,0xc4,0xc5,
        0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,0xe1,0xe2,
        0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf1,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,
        0xf9,0xfa
    };
    static const UINT8 bits_ac_chr[17] = {0,0,2,1,2,4,4,3,4,7,5,4,4,0,1,2,0x77};
    static const UINT8 val_ac_chr[] = {
        0x00,0x01,0x02,0x03,0x11,0x04,0x05,0x21,0x31,0x06,0x12,0x41,0x51,0x07,0x61,0x71,
        0x13,0x22,0x32,0x81,0x08,0x14,0x42,0x91,0xa1,0xb1,0xc1,0x09,0x23,0x33,0x52,0xf0,
        0x15,0x62,0x72,0xd1,0x0a,0x16,0x24,0x34,0xe1,0x25,0xf1,0x17,0x18,0x19,0x1a,0x26,
        0x27,0x28,0x29,0x2a,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,
        0x49,0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,
        0x69,0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x82,0x83,0x84,0x85,0x86,0x87,
        0x88,0x89,0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,
        0xa6,0xa7,0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,
        0xc4,0xc5,0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,
        0xe2,0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,
        0xf9,0xfa
    };
    auto add_tbl = [&](JHUFF_TBL** slot, const UINT8* bits, const UINT8* vals, size_t nvals) {
        if (*slot == nullptr) {
            *slot = jpeg_alloc_huff_table(reinterpret_cast<j_common_ptr>(cinfo));
            std::memcpy((*slot)->bits, bits, 17);
            std::memcpy((*slot)->huffval, vals, nvals);
        }
    };
    add_tbl(&cinfo->dc_huff_tbl_ptrs[0], bits_dc_lum, val_dc_lum, sizeof(val_dc_lum));
    add_tbl(&cinfo->dc_huff_tbl_ptrs[1], bits_dc_chr, val_dc_chr, sizeof(val_dc_chr));
    add_tbl(&cinfo->ac_huff_tbl_ptrs[0], bits_ac_lum, val_ac_lum, sizeof(val_ac_lum));
    add_tbl(&cinfo->ac_huff_tbl_ptrs[1], bits_ac_chr, val_ac_chr, sizeof(val_ac_chr));
}

bool decode_mjpeg(const uint8_t* src, size_t len, int expect_w, int expect_h, uint8_t* dst) {
    if (!src || len < 2) return false;
    jpeg_decompress_struct cinfo{};
    JpegErrMgr jerr{};
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpeg_error_exit_cb;
    if (setjmp(jerr.setjmp_buf)) {
        jpeg_destroy_decompress(&cinfo);
        return false;
    }
    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, src, static_cast<unsigned long>(len));
    if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
        jpeg_destroy_decompress(&cinfo);
        return false;
    }
    install_standard_mjpeg_huffman(&cinfo);
    cinfo.out_color_space = JCS_RGB;
    jpeg_start_decompress(&cinfo);
    int w = static_cast<int>(cinfo.output_width);
    int h = static_cast<int>(cinfo.output_height);
    if (w != expect_w || h != expect_h) {
        jpeg_destroy_decompress(&cinfo);
        return false;
    }
    while (static_cast<int>(cinfo.output_scanline) < h) {
        JSAMPROW row = dst + static_cast<size_t>(cinfo.output_scanline) * w * 3;
        jpeg_read_scanlines(&cinfo, &row, 1);
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    return true;
}
#endif

bool decode_pixel_format(const uint8_t* src, size_t len, int w, int h,
                         const std::string& fourcc, uint8_t* dst) {
    if (fourcc == "NV12") {
        decode_nv12(src, len, w, h, dst);
        return true;
    } else if (fourcc == "YU12" || fourcc == "I420") {
        decode_yu12(src, len, w, h, false, dst);
        return true;
    } else if (fourcc == "YV12") {
        decode_yu12(src, len, w, h, true, dst);
        return true;
    } else if (fourcc == "YUYV") {
        decode_yuyv(src, len, w, h, false, dst);
        return true;
    } else if (fourcc == "YVYU") {
        decode_yuyv(src, len, w, h, true, dst);
        return true;
    } else if (fourcc == "UYVY") {
        decode_uyvy(src, len, w, h, dst);
        return true;
    } else if (fourcc == "RGB3" || fourcc == "RGB24") {
        size_t n = static_cast<size_t>(w) * h * 3;
        if (len < n) return false;
        std::memcpy(dst, src, n);
        return true;
    } else if (fourcc == "BGR3" || fourcc == "BGR24") {
        size_t n = static_cast<size_t>(w) * h;
        if (len < n * 3) return false;
        for (size_t i = 0; i < n; ++i) {
            dst[3 * i + 0] = src[3 * i + 2];
            dst[3 * i + 1] = src[3 * i + 1];
            dst[3 * i + 2] = src[3 * i + 0];
        }
        return true;
    } else if (fourcc == "GREY" || fourcc == "Y800") {
        size_t n = static_cast<size_t>(w) * h;
        if (len < n) return false;
        for (size_t i = 0; i < n; ++i) {
            uint8_t g = src[i];
            dst[3 * i + 0] = g;
            dst[3 * i + 1] = g;
            dst[3 * i + 2] = g;
        }
        return true;
    }
#ifdef LITORCH_WITH_LIBJPEG
    else if (fourcc == "MJPG" || fourcc == "JPEG") {
        return decode_mjpeg(src, len, w, h, dst);
    }
#endif
    return false;
}

// ==================== Part A: V4L2 Live Camera ====================

#ifdef LITORCH_WITH_V4L2

static int xioctl(int fd, unsigned long req, void* arg) {
    int r;
    do {
        r = ::ioctl(fd, req, arg);
    } while (r == -1 && errno == EINTR);
    return r;
}

static std::string fourcc_to_str(uint32_t f) {
    char buf[5];
    buf[0] = static_cast<char>(f & 0xFF);
    buf[1] = static_cast<char>((f >> 8) & 0xFF);
    buf[2] = static_cast<char>((f >> 16) & 0xFF);
    buf[3] = static_cast<char>((f >> 24) & 0xFF);
    buf[4] = '\0';
    return std::string(buf);
}

static uint32_t str_to_fourcc(const std::string& s) {
    std::string u = to_upper(s);
    if (u == "RGB24") return V4L2_PIX_FMT_RGB24;
    if (u == "BGR24") return V4L2_PIX_FMT_BGR24;
    if (u == "NV12")  return V4L2_PIX_FMT_NV12;
    if (u == "YUYV")  return V4L2_PIX_FMT_YUYV;
    if (u == "YVYU")  return V4L2_PIX_FMT_YVYU;
    if (u == "UYVY")  return V4L2_PIX_FMT_UYVY;
    if (u == "YU12" || u == "I420") return V4L2_PIX_FMT_YUV420;
    if (u == "YV12")  return V4L2_PIX_FMT_YVU420;
    if (u == "MJPG" || u == "JPEG") return V4L2_PIX_FMT_MJPEG;
    if (u == "GREY")  return V4L2_PIX_FMT_GREY;
    if (u.size() == 4) {
        return v4l2_fourcc(u[0], u[1], u[2], u[3]);
    }
    return 0;
}

static uint32_t resolve_v4l2_ctrl_id(const Val& v, const char* ctx) {
    if (v.is_int()) return static_cast<uint32_t>(v.as_int());
    std::string s = to_lower(sym_or_str(v, ctx));
    if (s == "brightness")           return V4L2_CID_BRIGHTNESS;
    if (s == "contrast")             return V4L2_CID_CONTRAST;
    if (s == "saturation")           return V4L2_CID_SATURATION;
    if (s == "hue")                  return V4L2_CID_HUE;
    if (s == "gain")                 return V4L2_CID_GAIN;
    if (s == "auto-gain")            return V4L2_CID_AUTOGAIN;
    if (s == "gamma")                return V4L2_CID_GAMMA;
    if (s == "sharpness")            return V4L2_CID_SHARPNESS;
    if (s == "backlight")            return V4L2_CID_BACKLIGHT_COMPENSATION;
    if (s == "power-line-freq")      return V4L2_CID_POWER_LINE_FREQUENCY;
    if (s == "auto-white-balance" || s == "awb") return V4L2_CID_AUTO_WHITE_BALANCE;
    if (s == "white-balance" || s == "wb-temp")  return V4L2_CID_WHITE_BALANCE_TEMPERATURE;
    if (s == "auto-exposure")        return V4L2_CID_EXPOSURE_AUTO;
    if (s == "exposure")             return V4L2_CID_EXPOSURE_ABSOLUTE;
    if (s == "auto-focus")           return V4L2_CID_FOCUS_AUTO;
    if (s == "focus")                return V4L2_CID_FOCUS_ABSOLUTE;
    if (s == "zoom")                 return V4L2_CID_ZOOM_ABSOLUTE;
    if (s == "pan")                  return V4L2_CID_PAN_ABSOLUTE;
    if (s == "tilt")                 return V4L2_CID_TILT_ABSOLUTE;
    throw LispError(std::string(ctx) + ": unknown V4L2 control '" + s + "'");
}

struct MmapBuf {
    void* start = MAP_FAILED;
    size_t length = 0;
};

struct V4L2Camera {
    int fd = -1;
    std::string device;
    std::string card;
    int width = 0;
    int height = 0;
    double fps = 30.0;
    uint32_t pixfmt = 0;
    std::string fourcc;
    std::vector<MmapBuf> buffers;

    std::atomic<bool> running{false};
    std::thread grab_thread;
    std::mutex mtx;
    std::condition_variable cv;
    std::vector<uint8_t> latest_rgb;
    uint64_t frame_seq = 0;
    uint64_t last_read_seq = 0;
    double frame_ts = 0.0;

    ~V4L2Camera() { close(); }

    void close() {
        running.store(false);
        if (grab_thread.joinable()) {
            grab_thread.join();
        }
        if (fd >= 0) {
            enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            xioctl(fd, VIDIOC_STREAMOFF, &type);
            for (auto& b : buffers) {
                if (b.start != MAP_FAILED && b.length > 0) {
                    ::munmap(b.start, b.length);
                }
            }
            buffers.clear();
            ::close(fd);
            fd = -1;
        }
    }

    void capture_loop() {
        std::vector<uint8_t> scratch(static_cast<size_t>(width) * height * 3);
        while (running.load()) {
            struct pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLIN;
            int pr = ::poll(&pfd, 1, 100);
            if (pr <= 0) continue;
            if (!(pfd.revents & POLLIN)) continue;

            struct v4l2_buffer buf{};
            buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            buf.memory = V4L2_MEMORY_MMAP;
            if (xioctl(fd, VIDIOC_DQBUF, &buf) < 0) {
                if (errno == EAGAIN) continue;
                break;
            }

            if (buf.index < buffers.size() && buf.bytesused > 0) {
                const uint8_t* raw = static_cast<const uint8_t*>(buffers[buf.index].start);
                bool ok = decode_pixel_format(raw, buf.bytesused, width, height, fourcc, scratch.data());
                if (ok) {
                    double ts = static_cast<double>(buf.timestamp.tv_sec)
                              + static_cast<double>(buf.timestamp.tv_usec) * 1e-6;
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        if (latest_rgb.size() != scratch.size()) latest_rgb.resize(scratch.size());
                        std::memcpy(latest_rgb.data(), scratch.data(), scratch.size());
                        frame_ts = ts;
                        ++frame_seq;
                    }
                    cv.notify_all();
                }
            }
            if (xioctl(fd, VIDIOC_QBUF, &buf) < 0) {
                break;
            }
        }
    }
};

static const char* kCamTag = "V4L2Camera";

Val wrap_cam(std::unique_ptr<V4L2Camera> cam) {
    V4L2Camera* raw = cam.release();
    return Val::adopt(new PointerObj(raw, kCamTag, [](void* p) {
        delete static_cast<V4L2Camera*>(p);
    }));
}

V4L2Camera* unwrap_cam(const Val& v, const char* ctx) {
    if (!v.is_pointer() || v.as_pointer()->tag() != kCamTag) {
        throw LispError(std::string(ctx) + ": expected V4L2Camera handle");
    }
    auto* p = static_cast<V4L2Camera*>(v.as_pointer()->ptr());
    if (!p) throw LispError(std::string(ctx) + ": null V4L2Camera handle");
    return p;
}

Val fn_v4l2_list_devices(const std::vector<Val>& args) {
    if (!args.empty()) throw LispError("v4l2-list-devices: takes 0 arguments");
    std::vector<Val> out;
    for (int i = 0; i < 64; ++i) {
        std::string path = "/dev/video" + std::to_string(i);
        int fd = ::open(path.c_str(), O_RDWR | O_NONBLOCK);
        if (fd < 0) continue;
        struct v4l2_capability cap{};
        if (xioctl(fd, VIDIOC_QUERYCAP, &cap) == 0) {
            uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS)
                          ? cap.device_caps : cap.capabilities;
            if ((caps & V4L2_CAP_VIDEO_CAPTURE) && (caps & V4L2_CAP_STREAMING)) {
                std::vector<Val> fmts;
                struct v4l2_fmtdesc fdsc{};
                fdsc.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
                for (fdsc.index = 0; xioctl(fd, VIDIOC_ENUM_FMT, &fdsc) == 0; ++fdsc.index) {
                    fmts.push_back(make_string(fourcc_to_str(fdsc.pixelformat)));
                }
                if (!fmts.empty()) {
                    Val d = make_dict();
                    auto* dm = d.as_dict();
                    dm->set_sym("device",   make_string(path));
                    dm->set_sym("card",     make_string(reinterpret_cast<const char*>(cap.card)));
                    dm->set_sym("driver",   make_string(reinterpret_cast<const char*>(cap.driver)));
                    dm->set_sym("bus-info", make_string(reinterpret_cast<const char*>(cap.bus_info)));
                    dm->set_sym("formats",  make_list(fmts));
                    out.push_back(d);
                }
            }
        }
        ::close(fd);
    }
    return make_list(out);
}

Val fn_v4l2_list_formats(const std::vector<Val>& args) {
    if (args.size() != 1 || !args[0].is_string()) {
        throw LispError("v4l2-list-formats: expects (device-path)");
    }
    std::string path = args[0].as_string()->value();
    int fd = ::open(path.c_str(), O_RDWR | O_NONBLOCK);
    if (fd < 0) {
        throw LispError("v4l2-list-formats: cannot open '" + path + "': " + std::strerror(errno));
    }
    std::vector<Val> out;
    struct v4l2_fmtdesc fdsc{};
    fdsc.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    for (fdsc.index = 0; xioctl(fd, VIDIOC_ENUM_FMT, &fdsc) == 0; ++fdsc.index) {
        std::vector<Val> sizes;
        struct v4l2_frmsizeenum fsz{};
        fsz.pixel_format = fdsc.pixelformat;
        for (fsz.index = 0; xioctl(fd, VIDIOC_ENUM_FRAMESIZES, &fsz) == 0; ++fsz.index) {
            if (fsz.type == V4L2_FRMSIZE_TYPE_DISCRETE) {
                std::vector<Val> fps_list;
                struct v4l2_frmivalenum fiv{};
                fiv.pixel_format = fdsc.pixelformat;
                fiv.width = fsz.discrete.width;
                fiv.height = fsz.discrete.height;
                for (fiv.index = 0; xioctl(fd, VIDIOC_ENUM_FRAMEINTERVALS, &fiv) == 0; ++fiv.index) {
                    if (fiv.type == V4L2_FRMIVAL_TYPE_DISCRETE && fiv.discrete.numerator > 0) {
                        double fps = static_cast<double>(fiv.discrete.denominator)
                                   / static_cast<double>(fiv.discrete.numerator);
                        fps_list.push_back(Val::make_float(fps));
                    }
                }
                Val sd = make_dict();
                auto* sm = sd.as_dict();
                sm->set_sym("width",  Val::make_int(fsz.discrete.width));
                sm->set_sym("height", Val::make_int(fsz.discrete.height));
                sm->set_sym("fps",    make_list(fps_list));
                sizes.push_back(sd);
            }
        }
        Val d = make_dict();
        auto* dm = d.as_dict();
        dm->set_sym("fourcc",      make_string(fourcc_to_str(fdsc.pixelformat)));
        dm->set_sym("description", make_string(reinterpret_cast<const char*>(fdsc.description)));
        dm->set_sym("sizes",       make_list(sizes));
        out.push_back(d);
    }
    ::close(fd);
    return make_list(out);
}

// (v4l2-open [device="/dev/video0"] [width=0] [height=0] [fps=30] [fourcc="auto"] [buffers=4])
Val fn_v4l2_open(const std::vector<Val>& args) {
    if (args.size() > 6) {
        throw LispError("v4l2-open: expects ([device] [width] [height] [fps] [fourcc] [buffers])");
    }
    std::string device = (!args.empty()) ? args[0].as_string()->value() : "/dev/video0";
    int req_w = (args.size() >= 2) ? static_cast<int>(args[1].as_int()) : 0;
    int req_h = (args.size() >= 3) ? static_cast<int>(args[2].as_int()) : 0;
    int req_fps = (args.size() >= 4) ? static_cast<int>(args[3].as_number()) : 30;
    std::string req_fmt = (args.size() >= 5) ? to_upper(sym_or_str(args[4], "v4l2-open")) : "AUTO";
    int nbufs = (args.size() >= 6) ? std::max(2, std::min(16, static_cast<int>(args[5].as_int()))) : 4;

    int fd = ::open(device.c_str(), O_RDWR | O_NONBLOCK);
    if (fd < 0) {
        throw LispError("v4l2-open: cannot open '" + device + "': " + std::strerror(errno));
    }

    struct v4l2_capability cap{};
    if (xioctl(fd, VIDIOC_QUERYCAP, &cap) < 0) {
        ::close(fd);
        throw LispError("v4l2-open: VIDIOC_QUERYCAP failed on '" + device + "'");
    }
    uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS)
                  ? cap.device_caps : cap.capabilities;
    if (!(caps & V4L2_CAP_VIDEO_CAPTURE) || !(caps & V4L2_CAP_STREAMING)) {
        ::close(fd);
        throw LispError("v4l2-open: '" + device + "' is not a streaming V4L2 capture device");
    }

    // Enumerate supported pixel formats to pick a decodable format automatically
    std::vector<uint32_t> avail_fmts;
    struct v4l2_fmtdesc fdsc{};
    fdsc.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    for (fdsc.index = 0; xioctl(fd, VIDIOC_ENUM_FMT, &fdsc) == 0; ++fdsc.index) {
        avail_fmts.push_back(fdsc.pixelformat);
    }

    uint32_t chosen_fmt = 0;
    if (req_fmt != "AUTO") {
        chosen_fmt = str_to_fourcc(req_fmt);
        if (chosen_fmt == 0) {
            ::close(fd);
            throw LispError("v4l2-open: unsupported pixel format '" + req_fmt + "'");
        }
    } else {
        const uint32_t pref[] = {
            V4L2_PIX_FMT_RGB24, V4L2_PIX_FMT_NV12, V4L2_PIX_FMT_YUYV,
            V4L2_PIX_FMT_UYVY, V4L2_PIX_FMT_YUV420,
#ifdef LITORCH_WITH_LIBJPEG
            V4L2_PIX_FMT_MJPEG,
#endif
            V4L2_PIX_FMT_BGR24, V4L2_PIX_FMT_GREY
        };
        for (uint32_t pf : pref) {
            if (std::find(avail_fmts.begin(), avail_fmts.end(), pf) != avail_fmts.end()) {
                chosen_fmt = pf;
                break;
            }
        }
        if (chosen_fmt == 0 && !avail_fmts.empty()) chosen_fmt = avail_fmts[0];
    }

    struct v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    xioctl(fd, VIDIOC_G_FMT, &fmt);
    if (req_w > 0) fmt.fmt.pix.width = static_cast<uint32_t>(req_w);
    if (req_h > 0) fmt.fmt.pix.height = static_cast<uint32_t>(req_h);
    if (chosen_fmt != 0) fmt.fmt.pix.pixelformat = chosen_fmt;
    fmt.fmt.pix.field = V4L2_FIELD_ANY;
    if (xioctl(fd, VIDIOC_S_FMT, &fmt) < 0) {
        ::close(fd);
        throw LispError("v4l2-open: VIDIOC_S_FMT failed on '" + device + "': " + std::strerror(errno));
    }

    std::string fourcc = fourcc_to_str(fmt.fmt.pix.pixelformat);
    if (fmt.fmt.pix.width == 0 || fmt.fmt.pix.height == 0) {
        ::close(fd);
        throw LispError("v4l2-open: device returned 0x0 frame dimensions");
    }

    // Request target FPS (best-effort; v4l2loopback may keep native rate)
    double actual_fps = static_cast<double>(req_fps);
    struct v4l2_streamparm sp{};
    sp.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd, VIDIOC_G_PARM, &sp) == 0 && (sp.parm.capture.capability & V4L2_CAP_TIMEPERFRAME)) {
        if (req_fps > 0) {
            sp.parm.capture.timeperframe.numerator = 1;
            sp.parm.capture.timeperframe.denominator = static_cast<uint32_t>(req_fps);
            xioctl(fd, VIDIOC_S_PARM, &sp);
        }
        if (sp.parm.capture.timeperframe.numerator > 0) {
            actual_fps = static_cast<double>(sp.parm.capture.timeperframe.denominator)
                       / static_cast<double>(sp.parm.capture.timeperframe.numerator);
        }
    }

    // Request MMAP ring buffers
    struct v4l2_requestbuffers req{};
    req.count = static_cast<uint32_t>(nbufs);
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd, VIDIOC_REQBUFS, &req) < 0 || req.count < 1) {
        ::close(fd);
        throw LispError("v4l2-open: VIDIOC_REQBUFS (MMAP) failed: " + std::string(std::strerror(errno)));
    }

    auto cam = std::make_unique<V4L2Camera>();
    cam->fd = fd;
    cam->device = device;
    cam->card = reinterpret_cast<const char*>(cap.card);
    cam->width = static_cast<int>(fmt.fmt.pix.width);
    cam->height = static_cast<int>(fmt.fmt.pix.height);
    cam->fps = actual_fps;
    cam->pixfmt = fmt.fmt.pix.pixelformat;
    cam->fourcc = fourcc;
    cam->buffers.resize(req.count);

    for (uint32_t i = 0; i < req.count; ++i) {
        struct v4l2_buffer buf{};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;
        if (xioctl(fd, VIDIOC_QUERYBUF, &buf) < 0) {
            throw LispError("v4l2-open: VIDIOC_QUERYBUF failed");
        }
        void* addr = ::mmap(nullptr, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, buf.m.offset);
        if (addr == MAP_FAILED) {
            throw LispError("v4l2-open: mmap failed");
        }
        cam->buffers[i] = {addr, buf.length};
        if (xioctl(fd, VIDIOC_QBUF, &buf) < 0) {
            throw LispError("v4l2-open: initial VIDIOC_QBUF failed");
        }
    }

    enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd, VIDIOC_STREAMON, &type) < 0) {
        throw LispError("v4l2-open: VIDIOC_STREAMON failed: " + std::string(std::strerror(errno)));
    }

    cam->running.store(true);
    cam->grab_thread = std::thread(&V4L2Camera::capture_loop, cam.get());
    return wrap_cam(std::move(cam));
}

// (v4l2-read cam [wait-new?=#t] [timeout-ms=2000] [layout='hwc] [dtype='uint8])
Val fn_v4l2_read(const std::vector<Val>& args) {
    if (args.empty() || args.size() > 5) {
        throw LispError("v4l2-read: expects (cam [wait-new?] [timeout-ms] [layout] [dtype])");
    }
    V4L2Camera* cam = unwrap_cam(args[0], "v4l2-read");
    if (cam->fd < 0) throw LispError("v4l2-read: camera is closed");

    bool wait_new = (args.size() >= 2) ? args[1].is_truthy() : true;
    int timeout_ms = (args.size() >= 3) ? static_cast<int>(args[2].as_int()) : 2000;
    std::string layout = (args.size() >= 4) ? to_lower(sym_or_str(args[3], "v4l2-read")) : "hwc";
    std::string dtype  = (args.size() >= 5) ? to_lower(sym_or_str(args[4], "v4l2-read")) : "uint8";

    std::unique_lock<std::mutex> lk(cam->mtx);
    uint64_t target_seq = wait_new ? (cam->last_read_seq + 1) : 1;
    if (cam->frame_seq < target_seq) {
        bool ready = cam->cv.wait_for(
            lk, std::chrono::milliseconds(std::max(0, timeout_ms)),
            [&]() { return cam->frame_seq >= target_seq || !cam->running.load(); });
        if (!ready || cam->frame_seq == 0 || cam->latest_rgb.empty()) {
            return Val::nil();
        }
    }
    cam->last_read_seq = cam->frame_seq;
    uint64_t seq = cam->frame_seq;
    double ts = cam->frame_ts;
    torch::Tensor t = rgb24_to_tensor(cam->latest_rgb.data(), cam->height, cam->width, layout, dtype);
    lk.unlock();

    return make_list({make_tensor(t), Val::make_float(ts), Val::make_int(static_cast<int64_t>(seq))});
}

Val fn_v4l2_info(const std::vector<Val>& args) {
    if (args.size() != 1) throw LispError("v4l2-info: expects (cam)");
    V4L2Camera* cam = unwrap_cam(args[0], "v4l2-info");
    std::lock_guard<std::mutex> lk(cam->mtx);
    Val d = make_dict();
    auto* dm = d.as_dict();
    dm->set_sym("device",          make_string(cam->device));
    dm->set_sym("card",            make_string(cam->card));
    dm->set_sym("width",           Val::make_int(cam->width));
    dm->set_sym("height",          Val::make_int(cam->height));
    dm->set_sym("fps",             Val::make_float(cam->fps));
    dm->set_sym("pixel-format",    make_string(cam->fourcc));
    dm->set_sym("frames-captured", Val::make_int(static_cast<int64_t>(cam->frame_seq)));
    dm->set_sym("open?",           Val::make_bool(cam->fd >= 0));
    return d;
}

Val fn_v4l2_controls(const std::vector<Val>& args) {
    if (args.size() != 1) throw LispError("v4l2-controls: expects (cam)");
    V4L2Camera* cam = unwrap_cam(args[0], "v4l2-controls");
    if (cam->fd < 0) throw LispError("v4l2-controls: camera is closed");
    std::vector<Val> out;
    struct v4l2_queryctrl qc{};
    qc.id = V4L2_CTRL_FLAG_NEXT_CTRL;
    while (xioctl(cam->fd, VIDIOC_QUERYCTRL, &qc) == 0) {
        if (!(qc.flags & V4L2_CTRL_FLAG_DISABLED) && qc.type != V4L2_CTRL_TYPE_CTRL_CLASS) {
            struct v4l2_control ctrl{};
            ctrl.id = qc.id;
            int cur_val = qc.default_value;
            if (xioctl(cam->fd, VIDIOC_G_CTRL, &ctrl) == 0) cur_val = ctrl.value;
            Val d = make_dict();
            auto* dm = d.as_dict();
            dm->set_sym("id",      Val::make_int(static_cast<int64_t>(qc.id)));
            dm->set_sym("name",    make_string(reinterpret_cast<const char*>(qc.name)));
            dm->set_sym("min",     Val::make_int(qc.minimum));
            dm->set_sym("max",     Val::make_int(qc.maximum));
            dm->set_sym("step",    Val::make_int(qc.step));
            dm->set_sym("default", Val::make_int(qc.default_value));
            dm->set_sym("value",   Val::make_int(cur_val));
            out.push_back(d);
        }
        qc.id |= V4L2_CTRL_FLAG_NEXT_CTRL;
    }
    return make_list(out);
}

Val fn_v4l2_get_ctrl(const std::vector<Val>& args) {
    if (args.size() != 2) throw LispError("v4l2-get-control: expects (cam ctrl-name-or-id)");
    V4L2Camera* cam = unwrap_cam(args[0], "v4l2-get-control");
    if (cam->fd < 0) throw LispError("v4l2-get-control: camera is closed");
    struct v4l2_control ctrl{};
    ctrl.id = resolve_v4l2_ctrl_id(args[1], "v4l2-get-control");
    if (xioctl(cam->fd, VIDIOC_G_CTRL, &ctrl) < 0) {
        throw LispError("v4l2-get-control: VIDIOC_G_CTRL failed: " + std::string(std::strerror(errno)));
    }
    return Val::make_int(ctrl.value);
}

Val fn_v4l2_set_ctrl(const std::vector<Val>& args) {
    if (args.size() != 3) throw LispError("v4l2-set-control!: expects (cam ctrl-name-or-id value)");
    V4L2Camera* cam = unwrap_cam(args[0], "v4l2-set-control!");
    if (cam->fd < 0) throw LispError("v4l2-set-control!: camera is closed");
    struct v4l2_control ctrl{};
    ctrl.id = resolve_v4l2_ctrl_id(args[1], "v4l2-set-control!");
    ctrl.value = static_cast<int32_t>(args[2].as_int());
    if (xioctl(cam->fd, VIDIOC_S_CTRL, &ctrl) < 0) {
        throw LispError("v4l2-set-control!: VIDIOC_S_CTRL failed: " + std::string(std::strerror(errno)));
    }
    return Val::make_bool(true);
}

Val fn_v4l2_close(const std::vector<Val>& args) {
    if (args.size() != 1) throw LispError("v4l2-close!: expects (cam)");
    V4L2Camera* cam = unwrap_cam(args[0], "v4l2-close!");
    cam->close();
    return Val::make_void();
}

#endif  // LITORCH_WITH_V4L2

// Pure pixel-format decoder exposed for testing & custom raw buffer decoding:
// (v4l2-decode-buffer raw-u8-tensor width height fourcc [layout='hwc] [dtype='uint8]) -> Tensor
Val fn_v4l2_decode_buffer(const std::vector<Val>& args) {
    if (args.size() < 4 || args.size() > 6) {
        throw LispError("v4l2-decode-buffer: expects (raw-u8 width height fourcc [layout] [dtype])");
    }
    if (!args[0].is_tensor()) throw LispError("v4l2-decode-buffer: expected uint8 Tensor");
    torch::Tensor raw = args[0].as_tensor()->tensor().to(torch::kCPU, torch::kUInt8).contiguous();
    int w = static_cast<int>(args[1].as_int());
    int h = static_cast<int>(args[2].as_int());
    std::string fourcc = to_upper(sym_or_str(args[3], "v4l2-decode-buffer"));
    std::string layout = (args.size() >= 5) ? to_lower(sym_or_str(args[4], "v4l2-decode-buffer")) : "hwc";
    std::string dtype  = (args.size() >= 6) ? to_lower(sym_or_str(args[5], "v4l2-decode-buffer")) : "uint8";

    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3, 0);
    if (!decode_pixel_format(raw.data_ptr<uint8_t>(), static_cast<size_t>(raw.numel()), w, h, fourcc, rgb.data())) {
        throw LispError("v4l2-decode-buffer: failed to decode fourcc '" + fourcc + "'");
    }
    return make_tensor(rgb24_to_tensor(rgb.data(), h, w, layout, dtype));
}

// ==================== Part B: FFmpeg Video Reader & Writer ====================

#ifdef LITORCH_WITH_FFMPEG

static std::string av_err_string(int errnum) {
    char buf[AV_ERROR_MAX_STRING_SIZE];
    av_strerror(errnum, buf, sizeof(buf));
    return std::string(buf);
}

struct FFmpegReader {
    std::string path;
    AVFormatContext* fmt_ctx = nullptr;
    AVCodecContext* dec_ctx = nullptr;
    SwsContext* sws_ctx = nullptr;
    AVFrame* frame = nullptr;
    AVPacket* pkt = nullptr;
    int video_stream_idx = -1;
    int src_w = 0, src_h = 0;
    int out_w = 0, out_h = 0;
    double fps = 0.0;
    double duration = 0.0;
    int64_t frame_count = -1;
    int64_t frames_read = 0;
    double last_pts_sec = 0.0;
    bool eof = false;
    bool drained = false;
    std::vector<uint8_t> rgb_buf;

    ~FFmpegReader() { close(); }

    void close() {
        if (sws_ctx) { sws_freeContext(sws_ctx); sws_ctx = nullptr; }
        if (frame)   { av_frame_free(&frame); }
        if (pkt)     { av_packet_free(&pkt); }
        if (dec_ctx) { avcodec_free_context(&dec_ctx); }
        if (fmt_ctx) { avformat_close_input(&fmt_ctx); }
        video_stream_idx = -1;
    }

    // Decode next video frame into rgb_buf. Returns false at EOF.
    bool next_frame(double& out_pts_sec) {
        if (!fmt_ctx || !dec_ctx) return false;
        while (true) {
            int ret = avcodec_receive_frame(dec_ctx, frame);
            if (ret == 0) {
                int64_t pts = (frame->best_effort_timestamp != AV_NOPTS_VALUE)
                            ? frame->best_effort_timestamp : frame->pts;
                AVRational tb = fmt_ctx->streams[video_stream_idx]->time_base;
                if (pts != AV_NOPTS_VALUE) {
                    out_pts_sec = static_cast<double>(pts) * av_q2d(tb);
                } else {
                    out_pts_sec = (fps > 0.0) ? (static_cast<double>(frames_read) / fps) : 0.0;
                }
                last_pts_sec = out_pts_sec;
                ++frames_read;

                uint8_t* dst_planes[4] = {rgb_buf.data(), nullptr, nullptr, nullptr};
                int dst_linesize[4] = {out_w * 3, 0, 0, 0};
                sws_scale(sws_ctx, frame->data, frame->linesize, 0, src_h, dst_planes, dst_linesize);
                av_frame_unref(frame);
                return true;
            } else if (ret == AVERROR_EOF) {
                drained = true;
                return false;
            } else if (ret != AVERROR(EAGAIN)) {
                return false;
            }

            // Need more packets
            if (eof) {
                if (!drained) {
                    avcodec_send_packet(dec_ctx, nullptr);
                    drained = true;
                    continue;
                }
                return false;
            }

            int r = av_read_frame(fmt_ctx, pkt);
            if (r < 0) {
                eof = true;
                avcodec_send_packet(dec_ctx, nullptr);
                continue;
            }
            if (pkt->stream_index == video_stream_idx) {
                avcodec_send_packet(dec_ctx, pkt);
            }
            av_packet_unref(pkt);
        }
    }
};

static const char* kReaderTag = "FFmpegReader";

Val wrap_reader(std::unique_ptr<FFmpegReader> r) {
    FFmpegReader* raw = r.release();
    return Val::adopt(new PointerObj(raw, kReaderTag, [](void* p) {
        delete static_cast<FFmpegReader*>(p);
    }));
}

FFmpegReader* unwrap_reader(const Val& v, const char* ctx) {
    if (!v.is_pointer() || v.as_pointer()->tag() != kReaderTag) {
        throw LispError(std::string(ctx) + ": expected FFmpegReader handle");
    }
    auto* p = static_cast<FFmpegReader*>(v.as_pointer()->ptr());
    if (!p) throw LispError(std::string(ctx) + ": null FFmpegReader handle");
    return p;
}

Val fn_ffmpeg_version(const std::vector<Val>& args) {
    if (!args.empty()) throw LispError("ffmpeg-version: takes 0 arguments");
    unsigned fv = avformat_version();
    unsigned cv = avcodec_version();
    char buf[128];
    std::snprintf(buf, sizeof(buf), "FFmpeg avformat %u.%u.%u / avcodec %u.%u.%u",
                  AV_VERSION_MAJOR(fv), AV_VERSION_MINOR(fv), AV_VERSION_MICRO(fv),
                  AV_VERSION_MAJOR(cv), AV_VERSION_MINOR(cv), AV_VERSION_MICRO(cv));
    return make_string(buf);
}

// (ffmpeg-open path [out-width=0] [out-height=0] [threads=0]) -> FFmpegReader
Val fn_ffmpeg_open(const std::vector<Val>& args) {
    if (args.empty() || args.size() > 4 || !args[0].is_string()) {
        throw LispError("ffmpeg-open: expects (path [out-width] [out-height] [threads])");
    }
    std::string path = args[0].as_string()->value();
    int req_w = (args.size() >= 2) ? static_cast<int>(args[1].as_int()) : 0;
    int req_h = (args.size() >= 3) ? static_cast<int>(args[2].as_int()) : 0;
    int threads = (args.size() >= 4) ? static_cast<int>(args[3].as_int()) : 0;

    auto r = std::make_unique<FFmpegReader>();
    r->path = path;

    int err = avformat_open_input(&r->fmt_ctx, path.c_str(), nullptr, nullptr);
    if (err < 0) {
        throw LispError("ffmpeg-open: cannot open '" + path + "': " + av_err_string(err));
    }
    err = avformat_find_stream_info(r->fmt_ctx, nullptr);
    if (err < 0) {
        throw LispError("ffmpeg-open: failed to find stream info: " + av_err_string(err));
    }

    const AVCodec* codec = nullptr;
    int stream_idx = av_find_best_stream(r->fmt_ctx, AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0);
    if (stream_idx < 0 || !codec) {
        throw LispError("ffmpeg-open: no video stream found in '" + path + "'");
    }
    r->video_stream_idx = stream_idx;
    AVStream* st = r->fmt_ctx->streams[stream_idx];

    r->dec_ctx = avcodec_alloc_context3(codec);
    if (!r->dec_ctx) throw LispError("ffmpeg-open: avcodec_alloc_context3 failed");
    if (avcodec_parameters_to_context(r->dec_ctx, st->codecpar) < 0) {
        throw LispError("ffmpeg-open: avcodec_parameters_to_context failed");
    }
    r->dec_ctx->thread_count = threads;
    err = avcodec_open2(r->dec_ctx, codec, nullptr);
    if (err < 0) {
        throw LispError("ffmpeg-open: avcodec_open2 failed: " + av_err_string(err));
    }

    r->src_w = r->dec_ctx->width;
    r->src_h = r->dec_ctx->height;
    r->out_w = (req_w > 0) ? req_w : r->src_w;
    r->out_h = (req_h > 0) ? req_h : r->src_h;
    if (r->src_w <= 0 || r->src_h <= 0) {
        throw LispError("ffmpeg-open: invalid video dimensions");
    }

    AVRational fr = av_guess_frame_rate(r->fmt_ctx, st, nullptr);
    if (fr.num > 0 && fr.den > 0) r->fps = av_q2d(fr);
    if (st->duration != AV_NOPTS_VALUE) {
        r->duration = static_cast<double>(st->duration) * av_q2d(st->time_base);
    } else if (r->fmt_ctx->duration != AV_NOPTS_VALUE) {
        r->duration = static_cast<double>(r->fmt_ctx->duration) / static_cast<double>(AV_TIME_BASE);
    }
    if (st->nb_frames > 0) {
        r->frame_count = st->nb_frames;
    } else if (r->duration > 0.0 && r->fps > 0.0) {
        r->frame_count = static_cast<int64_t>(std::llround(r->duration * r->fps));
    }

    r->sws_ctx = sws_getContext(
        r->src_w, r->src_h, r->dec_ctx->pix_fmt,
        r->out_w, r->out_h, AV_PIX_FMT_RGB24,
        SWS_BILINEAR, nullptr, nullptr, nullptr);
    if (!r->sws_ctx) throw LispError("ffmpeg-open: sws_getContext failed");

    r->frame = av_frame_alloc();
    r->pkt = av_packet_alloc();
    r->rgb_buf.resize(static_cast<size_t>(r->out_w) * r->out_h * 3);
    return wrap_reader(std::move(r));
}

Val fn_ffmpeg_info(const std::vector<Val>& args) {
    if (args.size() != 1) throw LispError("ffmpeg-info: expects (reader)");
    FFmpegReader* r = unwrap_reader(args[0], "ffmpeg-info");
    Val d = make_dict();
    auto* dm = d.as_dict();
    dm->set_sym("path",         make_string(r->path));
    dm->set_sym("codec",        make_string((r->dec_ctx && r->dec_ctx->codec) ? r->dec_ctx->codec->name : "closed"));
    dm->set_sym("width",        Val::make_int(r->out_w));
    dm->set_sym("height",       Val::make_int(r->out_h));
    dm->set_sym("src-width",    Val::make_int(r->src_w));
    dm->set_sym("src-height",   Val::make_int(r->src_h));
    dm->set_sym("fps",          Val::make_float(r->fps));
    dm->set_sym("duration",     Val::make_float(r->duration));
    dm->set_sym("frame-count",  Val::make_int(r->frame_count));
    dm->set_sym("frames-read",  Val::make_int(r->frames_read));
    dm->set_sym("position",     Val::make_float(r->last_pts_sec));
    dm->set_sym("open?",        Val::make_bool(r->fmt_ctx != nullptr));
    return d;
}

// (ffmpeg-read reader [layout='hwc] [dtype='uint8]) -> (list tensor pts-sec frame-idx) or ()
Val fn_ffmpeg_read(const std::vector<Val>& args) {
    if (args.empty() || args.size() > 3) {
        throw LispError("ffmpeg-read: expects (reader [layout] [dtype])");
    }
    FFmpegReader* r = unwrap_reader(args[0], "ffmpeg-read");
    if (!r->fmt_ctx) throw LispError("ffmpeg-read: reader is closed");
    std::string layout = (args.size() >= 2) ? to_lower(sym_or_str(args[1], "ffmpeg-read")) : "hwc";
    std::string dtype  = (args.size() >= 3) ? to_lower(sym_or_str(args[2], "ffmpeg-read")) : "uint8";

    double pts_sec = 0.0;
    if (!r->next_frame(pts_sec)) return Val::nil();
    torch::Tensor t = rgb24_to_tensor(r->rgb_buf.data(), r->out_h, r->out_w, layout, dtype);
    return make_list({make_tensor(t), Val::make_float(pts_sec), Val::make_int(r->frames_read - 1)});
}

// (ffmpeg-read-batch reader n [stride=1] [layout='chw] [dtype='float32]) -> Tensor [T, ...] or ()
Val fn_ffmpeg_read_batch(const std::vector<Val>& args) {
    if (args.size() < 2 || args.size() > 5) {
        throw LispError("ffmpeg-read-batch: expects (reader n [stride] [layout] [dtype])");
    }
    FFmpegReader* r = unwrap_reader(args[0], "ffmpeg-read-batch");
    if (!r->fmt_ctx) throw LispError("ffmpeg-read-batch: reader is closed");
    int64_t n = std::max<int64_t>(1, args[1].as_int());
    int64_t stride = (args.size() >= 3) ? std::max<int64_t>(1, args[2].as_int()) : 1;
    std::string layout = (args.size() >= 4) ? to_lower(sym_or_str(args[3], "ffmpeg-read-batch")) : "chw";
    std::string dtype  = (args.size() >= 5) ? to_lower(sym_or_str(args[4], "ffmpeg-read-batch")) : "float32";

    std::vector<torch::Tensor> frames;
    frames.reserve(static_cast<size_t>(n));
    double pts = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        if (!r->next_frame(pts)) break;
        frames.push_back(rgb24_to_tensor(r->rgb_buf.data(), r->out_h, r->out_w, layout, dtype));
        for (int64_t s = 1; s < stride && i + 1 < n; ++s) {
            if (!r->next_frame(pts)) {
                i = n;
                break;
            }
        }
    }
    if (frames.empty()) return Val::nil();
    return make_tensor(torch::stack(frames, 0));
}

// (ffmpeg-seek! reader time-sec) -> #t
Val fn_ffmpeg_seek(const std::vector<Val>& args) {
    if (args.size() != 2) throw LispError("ffmpeg-seek!: expects (reader time-sec)");
    FFmpegReader* r = unwrap_reader(args[0], "ffmpeg-seek!");
    if (!r->fmt_ctx) throw LispError("ffmpeg-seek!: reader is closed");
    double target = std::max(0.0, args[1].as_number());

    AVStream* st = r->fmt_ctx->streams[r->video_stream_idx];
    int64_t ts = static_cast<int64_t>(target / av_q2d(st->time_base));
    if (st->start_time != AV_NOPTS_VALUE) ts += st->start_time;

    int err = av_seek_frame(r->fmt_ctx, r->video_stream_idx, ts, AVSEEK_FLAG_BACKWARD);
    if (err < 0) {
        throw LispError("ffmpeg-seek!: av_seek_frame failed: " + av_err_string(err));
    }
    avcodec_flush_buffers(r->dec_ctx);
    r->eof = false;
    r->drained = false;
    r->last_pts_sec = target;
    return Val::make_bool(true);
}

Val fn_ffmpeg_close(const std::vector<Val>& args) {
    if (args.size() != 1) throw LispError("ffmpeg-close!: expects (reader)");
    FFmpegReader* r = unwrap_reader(args[0], "ffmpeg-close!");
    r->close();
    return Val::make_void();
}

// ---- FFmpeg Video Writer ----

struct FFmpegWriter {
    std::string path;
    AVFormatContext* fmt_ctx = nullptr;
    AVCodecContext* enc_ctx = nullptr;
    AVStream* stream = nullptr;
    SwsContext* sws_ctx = nullptr;
    AVFrame* yuv_frame = nullptr;
    AVPacket* pkt = nullptr;
    int width = 0, height = 0;
    double fps = 30.0;
    int64_t pts = 0;
    bool open = false;

    ~FFmpegWriter() { close(); }

    void flush_packets() {
        while (true) {
            int ret = avcodec_receive_packet(enc_ctx, pkt);
            if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) break;
            if (ret < 0) break;
            av_packet_rescale_ts(pkt, enc_ctx->time_base, stream->time_base);
            pkt->stream_index = stream->index;
            av_interleaved_write_frame(fmt_ctx, pkt);
            av_packet_unref(pkt);
        }
    }

    void close() {
        if (open && enc_ctx && fmt_ctx) {
            avcodec_send_frame(enc_ctx, nullptr);
            flush_packets();
            av_write_trailer(fmt_ctx);
            open = false;
        }
        if (sws_ctx)   { sws_freeContext(sws_ctx); sws_ctx = nullptr; }
        if (yuv_frame) { av_frame_free(&yuv_frame); }
        if (pkt)       { av_packet_free(&pkt); }
        if (enc_ctx)   { avcodec_free_context(&enc_ctx); }
        if (fmt_ctx) {
            if (!(fmt_ctx->oformat->flags & AVFMT_NOFILE) && fmt_ctx->pb) {
                avio_closep(&fmt_ctx->pb);
            }
            avformat_free_context(fmt_ctx);
            fmt_ctx = nullptr;
        }
    }
};

static const char* kWriterTag = "FFmpegWriter";

Val wrap_writer(std::unique_ptr<FFmpegWriter> w) {
    FFmpegWriter* raw = w.release();
    return Val::adopt(new PointerObj(raw, kWriterTag, [](void* p) {
        delete static_cast<FFmpegWriter*>(p);
    }));
}

FFmpegWriter* unwrap_writer(const Val& v, const char* ctx) {
    if (!v.is_pointer() || v.as_pointer()->tag() != kWriterTag) {
        throw LispError(std::string(ctx) + ": expected FFmpegWriter handle");
    }
    auto* p = static_cast<FFmpegWriter*>(v.as_pointer()->ptr());
    if (!p) throw LispError(std::string(ctx) + ": null FFmpegWriter handle");
    return p;
}

// (ffmpeg-writer-open path width height [fps=30.0] [codec="auto"] [bitrate=4000000])
Val fn_ffmpeg_writer_open(const std::vector<Val>& args) {
    if (args.size() < 3 || args.size() > 6 || !args[0].is_string()) {
        throw LispError("ffmpeg-writer-open: expects (path width height [fps] [codec] [bitrate])");
    }
    std::string path = args[0].as_string()->value();
    int w = static_cast<int>(args[1].as_int());
    int h = static_cast<int>(args[2].as_int());
    double fps = (args.size() >= 4) ? args[3].as_number() : 30.0;
    std::string cname = (args.size() >= 5) ? to_lower(sym_or_str(args[4], "ffmpeg-writer-open")) : "auto";
    int64_t bitrate = (args.size() >= 6) ? args[5].as_int() : 4000000;
    if (w <= 0 || h <= 0 || (w % 2) != 0 || (h % 2) != 0) {
        throw LispError("ffmpeg-writer-open: width and height must be positive even integers (YUV420P)");
    }

    auto wr = std::make_unique<FFmpegWriter>();
    wr->path = path;
    wr->width = w;
    wr->height = h;
    wr->fps = fps;

    int err = avformat_alloc_output_context2(&wr->fmt_ctx, nullptr, nullptr, path.c_str());
    if (err < 0 || !wr->fmt_ctx) {
        throw LispError("ffmpeg-writer-open: cannot deduce output format for '" + path + "'");
    }

    const AVCodec* codec = nullptr;
    if (cname != "auto") {
        codec = avcodec_find_encoder_by_name(cname.c_str());
    } else {
        const char* prefs[] = {"libx264", "libopenh264", "mpeg4", "mjpeg"};
        for (const char* p : prefs) {
            codec = avcodec_find_encoder_by_name(p);
            if (codec) break;
        }
        if (!codec) codec = avcodec_find_encoder(wr->fmt_ctx->oformat->video_codec);
    }
    if (!codec) throw LispError("ffmpeg-writer-open: no suitable video encoder found");

    wr->stream = avformat_new_stream(wr->fmt_ctx, nullptr);
    if (!wr->stream) throw LispError("ffmpeg-writer-open: avformat_new_stream failed");
    wr->enc_ctx = avcodec_alloc_context3(codec);
    if (!wr->enc_ctx) throw LispError("ffmpeg-writer-open: avcodec_alloc_context3 failed");

    int fps_int = std::max(1, static_cast<int>(std::llround(fps)));
    wr->enc_ctx->width = w;
    wr->enc_ctx->height = h;
    wr->enc_ctx->time_base = AVRational{1, fps_int};
    wr->enc_ctx->framerate = AVRational{fps_int, 1};
    wr->enc_ctx->pix_fmt = AV_PIX_FMT_YUV420P;
    wr->enc_ctx->bit_rate = bitrate;
    wr->enc_ctx->gop_size = std::max(12, fps_int);
    if (wr->fmt_ctx->oformat->flags & AVFMT_GLOBALHEADER) {
        wr->enc_ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    }
    if (std::string(codec->name) == "libx264") {
        av_opt_set(wr->enc_ctx->priv_data, "preset", "fast", 0);
        av_opt_set(wr->enc_ctx->priv_data, "crf", "18", 0);
    }

    err = avcodec_open2(wr->enc_ctx, codec, nullptr);
    if (err < 0) {
        throw LispError("ffmpeg-writer-open: avcodec_open2 failed: " + av_err_string(err));
    }
    if (avcodec_parameters_from_context(wr->stream->codecpar, wr->enc_ctx) < 0) {
        throw LispError("ffmpeg-writer-open: avcodec_parameters_from_context failed");
    }
    wr->stream->time_base = wr->enc_ctx->time_base;

    if (!(wr->fmt_ctx->oformat->flags & AVFMT_NOFILE)) {
        err = avio_open(&wr->fmt_ctx->pb, path.c_str(), AVIO_FLAG_WRITE);
        if (err < 0) {
            throw LispError("ffmpeg-writer-open: cannot open output '" + path + "': " + av_err_string(err));
        }
    }
    err = avformat_write_header(wr->fmt_ctx, nullptr);
    if (err < 0) {
        throw LispError("ffmpeg-writer-open: avformat_write_header failed: " + av_err_string(err));
    }

    wr->yuv_frame = av_frame_alloc();
    wr->yuv_frame->format = wr->enc_ctx->pix_fmt;
    wr->yuv_frame->width = w;
    wr->yuv_frame->height = h;
    if (av_frame_get_buffer(wr->yuv_frame, 0) < 0) {
        throw LispError("ffmpeg-writer-open: av_frame_get_buffer failed");
    }
    wr->pkt = av_packet_alloc();
    wr->sws_ctx = sws_getContext(
        w, h, AV_PIX_FMT_RGB24,
        w, h, AV_PIX_FMT_YUV420P,
        SWS_BILINEAR, nullptr, nullptr, nullptr);
    if (!wr->sws_ctx) throw LispError("ffmpeg-writer-open: sws_getContext failed");

    wr->open = true;
    return wrap_writer(std::move(wr));
}

// (ffmpeg-writer-write! writer frame-tensor) -> frames-written
// Accepts [H, W, 3] or [3, H, W], uint8 (0..255) or float32 ([0..1]).
Val fn_ffmpeg_writer_write(const std::vector<Val>& args) {
    if (args.size() != 2 || !args[1].is_tensor()) {
        throw LispError("ffmpeg-writer-write!: expects (writer frame-tensor)");
    }
    FFmpegWriter* wr = unwrap_writer(args[0], "ffmpeg-writer-write!");
    if (!wr->open) throw LispError("ffmpeg-writer-write!: writer is closed");

    torch::Tensor t = args[1].as_tensor()->tensor().detach().to(torch::kCPU);
    if (t.dim() != 3) throw LispError("ffmpeg-writer-write!: frame must be 3D ([H,W,3] or [3,H,W])");
    if (t.size(0) == 3 && t.size(1) == wr->height && t.size(2) == wr->width) {
        t = t.permute({1, 2, 0});
    }
    if (t.size(0) != wr->height || t.size(1) != wr->width || t.size(2) != 3) {
        throw LispError("ffmpeg-writer-write!: frame dimensions do not match writer WxH");
    }
    if (t.scalar_type() != torch::kUInt8) {
        t = t.to(torch::kFloat32).clamp(0.0f, 1.0f).mul(255.0f).to(torch::kUInt8);
    }
    t = t.contiguous();

    av_frame_make_writable(wr->yuv_frame);
    const uint8_t* src_planes[4] = {t.data_ptr<uint8_t>(), nullptr, nullptr, nullptr};
    int src_linesize[4] = {wr->width * 3, 0, 0, 0};
    sws_scale(wr->sws_ctx, src_planes, src_linesize, 0, wr->height,
              wr->yuv_frame->data, wr->yuv_frame->linesize);
    wr->yuv_frame->pts = wr->pts++;

    int err = avcodec_send_frame(wr->enc_ctx, wr->yuv_frame);
    if (err < 0) {
        throw LispError("ffmpeg-writer-write!: avcodec_send_frame failed: " + av_err_string(err));
    }
    wr->flush_packets();
    return Val::make_int(wr->pts);
}

Val fn_ffmpeg_writer_close(const std::vector<Val>& args) {
    if (args.size() != 1) throw LispError("ffmpeg-writer-close!: expects (writer)");
    FFmpegWriter* wr = unwrap_writer(args[0], "ffmpeg-writer-close!");
    int64_t total = wr->pts;
    wr->close();
    return Val::make_int(total);
}

#endif  // LITORCH_WITH_FFMPEG

Val fn_video_capabilities(const std::vector<Val>& args) {
    if (!args.empty()) throw LispError("video-capabilities: takes 0 arguments");
    Val d = make_dict();
    auto* dm = d.as_dict();
#ifdef LITORCH_WITH_V4L2
    dm->set_sym("v4l2", Val::make_bool(true));
#else
    dm->set_sym("v4l2", Val::make_bool(false));
#endif
#ifdef LITORCH_WITH_AVFOUNDATION
    dm->set_sym("avfoundation", Val::make_bool(true));
#else
    dm->set_sym("avfoundation", Val::make_bool(false));
#endif
#ifdef LITORCH_WITH_LIBJPEG
    dm->set_sym("mjpeg", Val::make_bool(true));
#else
    dm->set_sym("mjpeg", Val::make_bool(false));
#endif
#ifdef LITORCH_WITH_FFMPEG
    dm->set_sym("ffmpeg", Val::make_bool(true));
#else
    dm->set_sym("ffmpeg", Val::make_bool(false));
#endif
    return d;
}

void def_builtin(EnvObj* env, const char* name, Val (*fn)(const std::vector<Val>&)) {
    env->define(name, make_builtin(name, [fn](const std::vector<Val>& args, EnvObj*) {
        return fn(args);
    }));
}

}  // namespace

#ifdef LITORCH_WITH_AVFOUNDATION
void register_avfoundation_builtins(litorch::EnvObj* env);
#endif

}  // namespace litorch_video

extern "C" LITORCH_EXPORT void litorch_init(litorch::EnvObj* env) {
    using namespace litorch_video;
#ifdef LITORCH_WITH_FFMPEG
    av_log_set_level(AV_LOG_ERROR);
#endif
    def_builtin(env, "video-capabilities",   fn_video_capabilities);
    def_builtin(env, "v4l2-decode-buffer",   fn_v4l2_decode_buffer);
#ifdef LITORCH_WITH_V4L2
    def_builtin(env, "v4l2-list-devices",    fn_v4l2_list_devices);
    def_builtin(env, "v4l2-list-formats",    fn_v4l2_list_formats);
    def_builtin(env, "v4l2-open",            fn_v4l2_open);
    def_builtin(env, "v4l2-read",            fn_v4l2_read);
    def_builtin(env, "v4l2-info",            fn_v4l2_info);
    def_builtin(env, "v4l2-controls",        fn_v4l2_controls);
    def_builtin(env, "v4l2-get-control",     fn_v4l2_get_ctrl);
    def_builtin(env, "v4l2-set-control!",    fn_v4l2_set_ctrl);
    def_builtin(env, "v4l2-close!",          fn_v4l2_close);
#endif
#ifdef LITORCH_WITH_AVFOUNDATION
    register_avfoundation_builtins(env);
#endif
#ifdef LITORCH_WITH_FFMPEG
    def_builtin(env, "ffmpeg-version",       fn_ffmpeg_version);
    def_builtin(env, "ffmpeg-open",          fn_ffmpeg_open);
    def_builtin(env, "ffmpeg-info",          fn_ffmpeg_info);
    def_builtin(env, "ffmpeg-read",          fn_ffmpeg_read);
    def_builtin(env, "ffmpeg-read-batch",    fn_ffmpeg_read_batch);
    def_builtin(env, "ffmpeg-seek!",         fn_ffmpeg_seek);
    def_builtin(env, "ffmpeg-close!",        fn_ffmpeg_close);
    def_builtin(env, "ffmpeg-writer-open",   fn_ffmpeg_writer_open);
    def_builtin(env, "ffmpeg-writer-write!", fn_ffmpeg_writer_write);
    def_builtin(env, "ffmpeg-writer-close!", fn_ffmpeg_writer_close);
#endif
}
