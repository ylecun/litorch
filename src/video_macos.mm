// src/video_macos.mm — Native macOS AVFoundation Live Camera Backend for LiTorch
//
// Build (macOS): compiled together with `src/video_ext.cpp` via `make video`
//                -> `build/liblitorch_video_macos.so`
// Links:         -framework AVFoundation -framework CoreMedia -framework CoreVideo -framework Foundation
//
// Registers `avf-*` Scheme builtins (`avf-list-devices`, `avf-list-formats`, `avf-open`,
// `avf-read`, `avf-info`, `avf-controls`, `avf-get-control`, `avf-set-control!`, `avf-close!`)
// called automatically by `lib/video.scm` when `(os-platform)` is `'macos`.

#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#define LITORCH_SKIP_ABI_EXPORT 1
#include "litorch_ffi.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace litorch_video {

using namespace litorch;

struct AvfCamera;

}  // namespace litorch_video

@interface LiTorchAvfDelegate : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate>
@property (nonatomic, assign) litorch_video::AvfCamera* owner;
@end

namespace litorch_video {

struct AvfCamera {
    AVCaptureSession* session = nil;
    AVCaptureDevice* device = nil;
    AVCaptureDeviceInput* input = nil;
    AVCaptureVideoDataOutput* output = nil;
    LiTorchAvfDelegate* delegate = nil;
    dispatch_queue_t queue = nullptr;

    std::string device_id;
    std::string card_name;
    int width = 0;
    int height = 0;
    double fps = 30.0;
    std::atomic<bool> is_open{false};

    std::mutex mtx;
    std::condition_variable cv;
    std::vector<uint8_t> latest_rgb;
    int latest_w = 0;
    int latest_h = 0;
    double latest_ts = 0.0;
    uint64_t seq = 0;
    uint64_t last_read_seq = 0;

    void on_frame(CMSampleBufferRef sampleBuffer) {
        CVImageBufferRef imgBuf = CMSampleBufferGetImageBuffer(sampleBuffer);
        if (!imgBuf) return;
        CVPixelBufferLockBaseAddress(imgBuf, kCVPixelBufferLock_ReadOnly);
        int w = static_cast<int>(CVPixelBufferGetWidth(imgBuf));
        int h = static_cast<int>(CVPixelBufferGetHeight(imgBuf));
        size_t stride = CVPixelBufferGetBytesPerRow(imgBuf);
        const uint8_t* base = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(imgBuf));

        CMTime pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer);
        double ts = CMTIME_IS_VALID(pts) ? CMTimeGetSeconds(pts) : 0.0;

        if (base && w > 0 && h > 0) {
            std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
            for (int y = 0; y < h; ++y) {
                const uint8_t* row = base + static_cast<size_t>(y) * stride;
                uint8_t* dst = rgb.data() + static_cast<size_t>(y) * w * 3;
                for (int x = 0; x < w; ++x) {
                    // 32BGRA -> RGB
                    dst[x * 3 + 0] = row[x * 4 + 2];
                    dst[x * 3 + 1] = row[x * 4 + 1];
                    dst[x * 3 + 2] = row[x * 4 + 0];
                }
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                latest_rgb = std::move(rgb);
                latest_w = w;
                latest_h = h;
                width = w;
                height = h;
                latest_ts = ts;
                ++seq;
            }
            cv.notify_all();
        }
        CVPixelBufferUnlockBaseAddress(imgBuf, kCVPixelBufferLock_ReadOnly);
    }

    void close() {
        is_open.store(false);
        cv.notify_all();
        if (session) {
            [session stopRunning];
            session = nil;
        }
        if (output) {
            [output setSampleBufferDelegate:nil queue:nullptr];
            output = nil;
        }
        delegate = nil;
        input = nil;
        device = nil;
        queue = nullptr;
    }

    ~AvfCamera() { close(); }
};

}  // namespace litorch_video

@implementation LiTorchAvfDelegate
- (void)captureOutput:(AVCaptureOutput*)captureOutput
didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
       fromConnection:(AVCaptureConnection*)connection {
    (void)captureOutput;
    (void)connection;
    if (self.owner && self.owner->is_open.load()) {
        self.owner->on_frame(sampleBuffer);
    }
}
@end

namespace litorch_video {

namespace {

NSArray<AVCaptureDevice*>* discover_avf_cameras() {
    NSMutableArray<AVCaptureDeviceType>* types = [NSMutableArray arrayWithObject:AVCaptureDeviceTypeBuiltInWideAngleCamera];
#if defined(__MAC_14_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_14_0
    if (@available(macOS 14.0, *)) {
        [types addObject:AVCaptureDeviceTypeExternal];
        [types addObject:AVCaptureDeviceTypeContinuityCamera];
    } else
#endif
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        [types addObject:AVCaptureDeviceTypeExternalUnknown];
#pragma clang diagnostic pop
    }
    AVCaptureDeviceDiscoverySession* ds =
        [AVCaptureDeviceDiscoverySession discoverySessionWithDeviceTypes:types
                                                               mediaType:AVMediaTypeVideo
                                                                position:AVCaptureDevicePositionUnspecified];
    return ds.devices ? ds.devices : @[];
}

AVCaptureDevice* resolve_avf_device(const std::string& spec) {
    NSArray<AVCaptureDevice*>* devs = discover_avf_cameras();
    if ([devs count] == 0) return nil;
    if (spec.empty() || spec == "default" || spec == "0") {
        return devs[0];
    }
    // Numeric index?
    char* endp = nullptr;
    long idx = std::strtol(spec.c_str(), &endp, 10);
    if (endp && *endp == '\0' && idx >= 0 && static_cast<NSUInteger>(idx) < [devs count]) {
        return devs[static_cast<NSUInteger>(idx)];
    }
    // Match uniqueID or localizedName substring
    NSString* q = [NSString stringWithUTF8String:spec.c_str()];
    for (AVCaptureDevice* d in devs) {
        if ([d.uniqueID isEqualToString:q] || [d.localizedName localizedCaseInsensitiveContainsString:q]) {
            return d;
        }
    }
    return nil;
}

AvfCamera* unwrap_avf(const Val& v, const char* ctx) {
    if (!v.is_pointer() || v.as_pointer()->tag() != "AvfCamera") {
        throw LispError(std::string(ctx) + ": expected AvfCamera handle");
    }
    return static_cast<AvfCamera*>(v.as_pointer()->ptr());
}

Val fn_avf_list_devices(const std::vector<Val>&) {
    @autoreleasepool {
        NSArray<AVCaptureDevice*>* devs = discover_avf_cameras();
        std::vector<Val> out;
        NSUInteger i = 0;
        for (AVCaptureDevice* d in devs) {
            Val entry = make_dict();
            auto* dm = entry.as_dict();
            dm->set_sym("index",  Val::make_int(static_cast<int64_t>(i)));
            dm->set_sym("device", make_string([d.uniqueID UTF8String] ? [d.uniqueID UTF8String] : std::to_string(i)));
            dm->set_sym("card",   make_string([d.localizedName UTF8String] ? [d.localizedName UTF8String] : "macOS Camera"));
            dm->set_sym("driver", make_string("avfoundation"));
            dm->set_sym("formats", vec_to_list({make_string("BGRA")}));
            out.push_back(std::move(entry));
            ++i;
        }
        return vec_to_list(out);
    }
}

Val fn_avf_list_formats(const std::vector<Val>& args) {
    @autoreleasepool {
        std::string spec = (!args.empty() && args[0].is_string()) ? args[0].as_string()->value() : "0";
        AVCaptureDevice* d = resolve_avf_device(spec);
        if (!d) return Val::make_nil();
        std::vector<Val> out;
        for (AVCaptureDeviceFormat* fmt in d.formats) {
            CMVideoDimensions dim = CMVideoFormatDescriptionGetDimensions(fmt.formatDescription);
            double max_fps = 30.0;
            for (AVFrameRateRange* r in fmt.videoSupportedFrameRateRanges) {
                if (r.maxFrameRate > max_fps) max_fps = r.maxFrameRate;
            }
            Val entry = make_dict();
            auto* dm = entry.as_dict();
            dm->set_sym("fourcc", make_string("BGRA"));
            dm->set_sym("width",  Val::make_int(dim.width));
            dm->set_sym("height", Val::make_int(dim.height));
            dm->set_sym("fps",    Val::make_float(max_fps));
            out.push_back(std::move(entry));
        }
        return vec_to_list(out);
    }
}

Val fn_avf_open(const std::vector<Val>& args) {
    @autoreleasepool {
        std::string spec = (args.size() >= 1) ? args[0].to_display() : "0";
        int req_w = (args.size() >= 2) ? static_cast<int>(args[1].as_number()) : 0;
        int req_h = (args.size() >= 3) ? static_cast<int>(args[2].as_number()) : 0;
        double req_fps = (args.size() >= 4) ? args[3].as_number() : 30.0;

        AVCaptureDevice* dev = resolve_avf_device(spec);
        if (!dev) {
            throw LispError("avf-open: camera not found: " + spec);
        }

        NSError* err = nil;
        AVCaptureDeviceInput* inp = [AVCaptureDeviceInput deviceInputWithDevice:dev error:&err];
        if (!inp || err) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
            throw LispError("avf-open: failed to open camera (" + msg + ")");
        }

        auto* cam = new AvfCamera();
        cam->device = dev;
        cam->input = inp;
        cam->device_id = [dev.uniqueID UTF8String] ? [dev.uniqueID UTF8String] : spec;
        cam->card_name = [dev.localizedName UTF8String] ? [dev.localizedName UTF8String] : "macOS Camera";
        cam->fps = req_fps > 0 ? req_fps : 30.0;

        cam->session = [[AVCaptureSession alloc] init];
        [cam->session beginConfiguration];
        if (req_w >= 1920 || req_h >= 1080) {
            if ([cam->session canSetSessionPreset:AVCaptureSessionPreset1920x1080])
                cam->session.sessionPreset = AVCaptureSessionPreset1920x1080;
        } else if (req_w >= 1280 || req_h >= 720) {
            if ([cam->session canSetSessionPreset:AVCaptureSessionPreset1280x720])
                cam->session.sessionPreset = AVCaptureSessionPreset1280x720;
        } else if (req_w > 0 && req_w <= 640) {
            if ([cam->session canSetSessionPreset:AVCaptureSessionPreset640x480])
                cam->session.sessionPreset = AVCaptureSessionPreset640x480;
        }

        if (![cam->session canAddInput:inp]) {
            delete cam;
            throw LispError("avf-open: cannot add camera input to AVCaptureSession");
        }
        [cam->session addInput:inp];

        cam->output = [[AVCaptureVideoDataOutput alloc] init];
        cam->output.alwaysDiscardsLateVideoFrames = YES;
        cam->output.videoSettings = @{
            (NSString*)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA)
        };
        if (![cam->session canAddOutput:cam->output]) {
            delete cam;
            throw LispError("avf-open: cannot add video output to AVCaptureSession");
        }
        [cam->session addOutput:cam->output];

        cam->delegate = [[LiTorchAvfDelegate alloc] init];
        cam->delegate.owner = cam;
        cam->queue = dispatch_queue_create("com.litorch.avf.capture", DISPATCH_QUEUE_SERIAL);
        [cam->output setSampleBufferDelegate:cam->delegate queue:cam->queue];
        [cam->session commitConfiguration];

        // Populate initial dimensions from activeFormat before first async frame arrives
        if (dev.activeFormat && dev.activeFormat.formatDescription) {
            CMVideoDimensions dim = CMVideoFormatDescriptionGetDimensions(dev.activeFormat.formatDescription);
            if (dim.width > 0 && dim.height > 0) {
                cam->width = dim.width;
                cam->height = dim.height;
            }
        }
        if (cam->width <= 0 || cam->height <= 0) {
            cam->width  = (req_w > 0) ? req_w : 1280;
            cam->height = (req_h > 0) ? req_h : 720;
        }

        cam->is_open.store(true);
        [cam->session startRunning];

        // Briefly wait for the first frame so sessionPreset scaling is reflected immediately
        {
            std::unique_lock<std::mutex> lk(cam->mtx);
            cam->cv.wait_for(lk, std::chrono::milliseconds(400), [&]() {
                return cam->seq >= 1;
            });
        }

        return Val::adopt(new PointerObj(cam, "AvfCamera", [](void* p) {
            delete static_cast<AvfCamera*>(p);
        }));
    }
}

Val fn_avf_read(const std::vector<Val>& args) {
    auto* cam = unwrap_avf(args.at(0), "avf-read");
    if (!cam->is_open.load()) throw LispError("avf-read: camera is closed");
    bool wait_new = (args.size() >= 2) ? args[1].is_truthy() : true;
    int timeout_ms = (args.size() >= 3) ? static_cast<int>(args[2].as_number()) : 2000;
    std::string layout = (args.size() >= 4) ? args[3].to_display() : "hwc";
    std::string dtype  = (args.size() >= 5) ? args[4].to_display() : "uint8";

    std::vector<uint8_t> rgb;
    int w = 0, h = 0;
    double ts = 0.0;
    uint64_t seq = 0;
    {
        std::unique_lock<std::mutex> lk(cam->mtx);
        uint64_t target_seq = wait_new ? (cam->last_read_seq + 1) : 1;
        bool ready = cam->cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() {
            return !cam->is_open.load() || (cam->seq >= target_seq && !cam->latest_rgb.empty());
        });
        if (!ready || cam->latest_rgb.empty()) return Val::make_nil();
        rgb = cam->latest_rgb;
        w = cam->latest_w;
        h = cam->latest_h;
        ts = cam->latest_ts;
        seq = cam->seq;
        cam->last_read_seq = seq;
    }

    torch::Tensor t = torch::from_blob(rgb.data(), {h, w, 3}, torch::kUInt8).clone();
    if (dtype == "float32" || dtype == "float") {
        t = t.to(torch::kFloat32).div_(255.0f);
    }
    if (layout == "chw") {
        t = t.permute({2, 0, 1}).contiguous();
    }
    return vec_to_list({make_tensor(std::move(t)), Val::make_float(ts), Val::make_int(static_cast<int64_t>(seq))});
}

Val fn_avf_info(const std::vector<Val>& args) {
    auto* cam = unwrap_avf(args.at(0), "avf-info");
    int w = 0, h = 0;
    {
        std::lock_guard<std::mutex> lk(cam->mtx);
        w = cam->width;
        h = cam->height;
    }
    Val d = make_dict();
    auto* dm = d.as_dict();
    dm->set_sym("backend",      make_symbol("avfoundation"));
    dm->set_sym("device",       make_string(cam->device_id));
    dm->set_sym("card",         make_string(cam->card_name));
    dm->set_sym("width",        Val::make_int(w));
    dm->set_sym("height",       Val::make_int(h));
    dm->set_sym("fps",          Val::make_float(cam->fps));
    dm->set_sym("pixel-format", make_string("BGRA"));
    dm->set_sym("open?",        Val::make_bool(cam->is_open.load()));
    return d;
}

Val fn_avf_controls(const std::vector<Val>& args) {
    (void)unwrap_avf(args.at(0), "avf-controls");
    // AVFoundation exposes exposure/focus/white-balance modes rather than integer V4L2 CIDs
    return Val::make_nil();
}

Val fn_avf_get_ctrl(const std::vector<Val>& args) {
    (void)unwrap_avf(args.at(0), "avf-get-control");
    return Val::make_bool(false);
}

Val fn_avf_set_ctrl(const std::vector<Val>& args) {
    (void)unwrap_avf(args.at(0), "avf-set-control!");
    return Val::make_bool(false);
}

Val fn_avf_close(const std::vector<Val>& args) {
    unwrap_avf(args.at(0), "avf-close!")->close();
    return Val::make_void();
}

}  // namespace

void register_avfoundation_builtins(litorch::EnvObj* env) {
    auto reg = [&](const char* name, Val (*fn)(const std::vector<Val>&)) {
        env->define(name, make_builtin(name, [fn](const std::vector<Val>& args, EnvObj*) {
            return fn(args);
        }));
    };
    reg("avf-list-devices",  fn_avf_list_devices);
    reg("avf-list-formats",  fn_avf_list_formats);
    reg("avf-open",          fn_avf_open);
    reg("avf-read",          fn_avf_read);
    reg("avf-info",          fn_avf_info);
    reg("avf-controls",      fn_avf_controls);
    reg("avf-get-control",   fn_avf_get_ctrl);
    reg("avf-set-control!",  fn_avf_set_ctrl);
    reg("avf-close!",        fn_avf_close);
}

}  // namespace litorch_video
