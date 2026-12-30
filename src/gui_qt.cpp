#include "litorch_ffi.hpp"
#include "eval.hpp"
#include "qt_handle.hpp"

#include <QApplication>
#include <QCheckBox>
#include <QColor>
#include <QColorDialog>
#include <QComboBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFont>
#include <QFontDatabase>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QIcon>
#include <QImage>
#include <QKeyEvent>
#include <QLabel>
#include <QLayout>
#include <QLibraryInfo>
#include <QLineEdit>
#include <QMessageBox>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPen>
#include <QPlainTextEdit>
#include <QPointer>
#include <QPolygonF>
#include <QProgressBar>
#include <QPushButton>
#include <QRegularExpression>
#include <QScrollBar>
#include <QSlider>
#include <QSplitter>
#include <QSurfaceFormat>
#include <QSyntaxHighlighter>
#include <QTextBlock>
#include <QTextCharFormat>
#include <QTextCursor>
#include <QTextEdit>
#include <QTimer>
#include <QTransform>
#include <QVBoxLayout>
#include <QWheelEvent>
#include <QWidget>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace litorch_qt {

using namespace litorch;

namespace {

Val wrap_qimage(QImage img) {
    auto* heap_img = new QImage(std::move(img));
    return Val::adopt(new PointerObj(heap_img, "QImage", [](void* raw) {
        delete static_cast<QImage*>(raw);
    }));
}

QImage& unwrap_qimage(const Val& v, const char* ctx) {
    if (!v.is_pointer() || v.as_pointer()->tag() != "QImage") {
        throw LispError(std::string(ctx) + ": expected Qt Image handle, got " + v.type_name());
    }
    auto* img = static_cast<QImage*>(v.as_pointer()->ptr());
    if (!img) {
        throw LispError(std::string(ctx) + ": Qt Image handle is null");
    }
    return *img;
}

QColor parse_color(const Val& v, const QColor& fallback = Qt::white);

void draw_line_on_image(QImage& img, const std::vector<Val>& args, size_t off) {
    QPainter p(&img);
    p.setRenderHint(QPainter::Antialiasing, true);
    QColor col = (args.size() > off + 4) ? parse_color(args[off + 4], Qt::white) : Qt::white;
    double lw = (args.size() > off + 5) ? args[off + 5].as_number() : 1.5;
    p.setPen(QPen(col, lw));
    p.drawLine(QPointF(args.at(off).as_number(), args.at(off + 1).as_number()),
               QPointF(args.at(off + 2).as_number(), args.at(off + 3).as_number()));
}

void draw_rect_on_image(QImage& img, const std::vector<Val>& args, size_t off) {
    QPainter p(&img);
    p.setRenderHint(QPainter::Antialiasing, true);
    QColor fill = (args.size() > off + 4) ? parse_color(args[off + 4], Qt::transparent) : Qt::transparent;
    QColor stroke = (args.size() > off + 5) ? parse_color(args[off + 5], Qt::white) : Qt::white;
    double lw = (args.size() > off + 6) ? args[off + 6].as_number() : 1.5;
    p.setBrush(fill == Qt::transparent ? QBrush(Qt::NoBrush) : QBrush(fill));
    p.setPen(stroke == Qt::transparent ? QPen(Qt::NoPen) : QPen(stroke, lw));
    p.drawRect(QRectF(args.at(off).as_number(), args.at(off + 1).as_number(),
                      args.at(off + 2).as_number(), args.at(off + 3).as_number()));
}

void draw_circle_on_image(QImage& img, const std::vector<Val>& args, size_t off) {
    QPainter p(&img);
    p.setRenderHint(QPainter::Antialiasing, true);
    double cx = args.at(off).as_number();
    double cy = args.at(off + 1).as_number();
    double r = args.at(off + 2).as_number();
    QColor fill = (args.size() > off + 3) ? parse_color(args[off + 3], Qt::transparent) : Qt::transparent;
    QColor stroke = (args.size() > off + 4) ? parse_color(args[off + 4], Qt::white) : Qt::white;
    double lw = (args.size() > off + 5) ? args[off + 5].as_number() : 1.5;
    p.setBrush(fill == Qt::transparent ? QBrush(Qt::NoBrush) : QBrush(fill));
    p.setPen(stroke == Qt::transparent ? QPen(Qt::NoPen) : QPen(stroke, lw));
    p.drawEllipse(QPointF(cx, cy), r, r);
}

void draw_text_on_image(QImage& img, const std::vector<Val>& args, size_t off) {
    QPainter p(&img);
    p.setRenderHint(QPainter::Antialiasing, true);
    double x = args.at(off).as_number();
    double y = args.at(off + 1).as_number();
    QString txt = QString::fromStdString(args.at(off + 2).to_display());
    QColor col = (args.size() > off + 3) ? parse_color(args[off + 3], Qt::white) : Qt::white;
    int pt = (args.size() > off + 4) ? static_cast<int>(args[off + 4].as_number()) : 12;
    QFont f = p.font();
    f.setPointSize(pt);
    p.setFont(f);
    p.setPen(col);
    p.drawText(QPointF(x, y), txt);
}

void draw_polygon_on_image(QImage& img, const std::vector<Val>& args, size_t off) {
    auto pts = list_to_vec(args.at(off), "draw-polygon!");
    if (pts.size() < 3) return;
    QPolygonF poly;
    poly.reserve(static_cast<int>(pts.size()));
    for (const auto& pt : pts) {
        auto xy = list_to_vec(pt, "polygon point");
        if (xy.size() != 2) throw LispError("draw-polygon!: each point must be (x y)");
        poly << QPointF(xy[0].as_number(), xy[1].as_number());
    }
    QPainter p(&img);
    p.setRenderHint(QPainter::Antialiasing, true);
    QColor fill = (args.size() > off + 1) ? parse_color(args[off + 1], Qt::transparent) : Qt::transparent;
    QColor stroke = (args.size() > off + 2) ? parse_color(args[off + 2], Qt::white) : Qt::white;
    double lw = (args.size() > off + 3) ? args[off + 3].as_number() : 1.5;
    p.setBrush(fill == Qt::transparent ? QBrush(Qt::NoBrush) : QBrush(fill));
    p.setPen(stroke == Qt::transparent ? QPen(Qt::NoPen) : QPen(stroke, lw));
    p.drawPolygon(poly);
}

void blit_qimage(QImage& dst,
                 const QImage& src,
                 const QRectF& src_rect,
                 const QRectF& dst_rect,
                 double angle_deg,
                 double opacity,
                 bool smooth) {
    QPainter p(&dst);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setRenderHint(QPainter::SmoothPixmapTransform, smooth);
    p.setCompositionMode(QPainter::CompositionMode_SourceOver);
    if (opacity < 1.0) {
        p.setOpacity(std::clamp(opacity, 0.0, 1.0));
    }
    if (angle_deg != 0.0) {
        QPointF center = dst_rect.center();
        p.translate(center);
        p.rotate(angle_deg);
        QRectF centered(-dst_rect.width() * 0.5, -dst_rect.height() * 0.5,
                        dst_rect.width(), dst_rect.height());
        p.drawImage(centered, src, src_rect);
    } else {
        p.drawImage(dst_rect, src, src_rect);
    }
}

torch::Tensor qimage_to_tensor(const QImage& input) {
    QImage rgba = (input.format() == QImage::Format_RGBA8888)
                      ? input
                      : input.convertToFormat(QImage::Format_RGBA8888);
    int h = rgba.height();
    int w = rgba.width();
    torch::Tensor t = torch::empty({h, w, 4}, torch::kUInt8);
    uint8_t* dst = t.data_ptr<uint8_t>();
    int64_t row_bytes = static_cast<int64_t>(w) * 4;
    for (int y = 0; y < h; ++y) {
        std::memcpy(dst + y * row_bytes, rgba.constScanLine(y), static_cast<size_t>(row_bytes));
    }
    return t;
}

struct CallbackSlot {
    Val proc;
    Rc<EnvObj> env;
    CallbackSlot(Val p, EnvObj* e) : proc(std::move(p)), env(Rc<EnvObj>::borrow(e)) {}

    void invoke(const std::vector<Val>& args) {
        try {
            (void)apply_proc(proc, args, env.get());
        } catch (const std::exception& e) {
            std::cerr << "[LiTorch GUI callback error] " << e.what() << "\n" << std::flush;
        }
    }

    bool invoke_bool(const std::vector<Val>& args) {
        try {
            Val r = apply_proc(proc, args, env.get());
            return r.is_truthy();
        } catch (const std::exception& e) {
            std::cerr << "[LiTorch GUI callback error] " << e.what() << "\n" << std::flush;
            return false;
        }
    }
};

// Persistent QApplication singleton.
QApplication* g_app = nullptr;
bool g_app_running = false;
int g_argc = 1;
char g_arg0[] = "litorch";
char* g_argv[] = {g_arg0, nullptr};

void qt_pump_events() {
    if (g_app) {
        g_app->processEvents(QEventLoop::AllEvents, 5);
    }
}

QApplication* ensure_app() {
    if (!g_app) {
        if (auto* existing = qobject_cast<QApplication*>(QCoreApplication::instance())) {
            g_app = existing;
        } else {
#ifdef __linux__
            // Under Wayland with XWayland active (DISPLAY set), minimal Qt 6 installations may
            // ship libqxcb.so without libqwayland*.so. Proactively select "xcb" when the
            // Wayland QPA plugin is absent so Qt does not emit a warning before falling back.
            if (!qEnvironmentVariableIsSet("QT_QPA_PLATFORM") &&
                (qEnvironmentVariableIsSet("WAYLAND_DISPLAY") ||
                 qEnvironmentVariable("XDG_SESSION_TYPE") == "wayland") &&
                qEnvironmentVariableIsSet("DISPLAY")) {
                QString pdir = qEnvironmentVariable("QT_QPA_PLATFORM_PLUGIN_PATH");
                if (pdir.isEmpty()) {
                    pdir = QLibraryInfo::path(QLibraryInfo::PluginsPath) + "/platforms";
                }
                QDir dir(pdir);
                bool has_wayland = !dir.entryList(QStringList() << "libqwayland*.so", QDir::Files).isEmpty();
                bool has_xcb = dir.exists("libqxcb.so");
                if (!has_wayland && has_xcb) {
                    qputenv("QT_QPA_PLATFORM", "xcb");
                }
            }
#endif
#ifdef __APPLE__
            // macOS Cocoa forbids sharing between Legacy 2.1 and OpenGL 3.3 Core contexts.
            // QOpenGLWidget requires QSurfaceFormat::setDefaultFormat() BEFORE QApplication
            // is constructed so the window compositor context and 3D widget context can share FBOs.
            QSurfaceFormat gl_fmt;
            gl_fmt.setVersion(3, 3);
            gl_fmt.setProfile(QSurfaceFormat::CoreProfile);
            gl_fmt.setDepthBufferSize(24);
            gl_fmt.setStencilBufferSize(8);
            gl_fmt.setSamples(4);
            QSurfaceFormat::setDefaultFormat(gl_fmt);
#endif
            g_app = new QApplication(g_argc, g_argv);
            g_app->setQuitOnLastWindowClosed(true);
        }
        litorch::set_repl_event_hook(qt_pump_events);
    }
    return g_app;
}

QColor parse_color(const Val& v, const QColor& fallback) {
    if (v.is_nil() || (v.is_bool() && !v.as_bool())) return Qt::transparent;
    if (v.is_string()) return QColor(QString::fromStdString(v.as_string()->value()));
    if (v.is_symbol()) return QColor(QString::fromStdString(v.as_symbol()->name()));
    if (v.is_cons()) {
        auto comps = list_to_vec(v, "color");
        if (comps.size() == 3) {
            return QColor(static_cast<int>(comps[0].as_number()),
                          static_cast<int>(comps[1].as_number()),
                          static_cast<int>(comps[2].as_number()));
        }
        if (comps.size() == 4) {
            return QColor(static_cast<int>(comps[0].as_number()),
                          static_cast<int>(comps[1].as_number()),
                          static_cast<int>(comps[2].as_number()),
                          static_cast<int>(comps[3].as_number()));
        }
    }
    return fallback;
}

std::string qt_key_to_name(int key, const QString& text) {
    switch (key) {
        case Qt::Key_Left: return "left";
        case Qt::Key_Right: return "right";
        case Qt::Key_Up: return "up";
        case Qt::Key_Down: return "down";
        case Qt::Key_Space: return "space";
        case Qt::Key_Return:
        case Qt::Key_Enter: return "return";
        case Qt::Key_Escape: return "escape";
        case Qt::Key_Tab: return "tab";
        case Qt::Key_Backspace: return "backspace";
        default: {
            if (key >= Qt::Key_A && key <= Qt::Key_Z) {
                return std::string(1, static_cast<char>('a' + (key - Qt::Key_A)));
            }
            if (key >= Qt::Key_0 && key <= Qt::Key_9) {
                return std::string(1, static_cast<char>('0' + (key - Qt::Key_0)));
            }
            if (!text.isEmpty()) {
                return text.toLower().toStdString();
            }
            return "key-" + std::to_string(key);
        }
    }
}

// Custom 2D drawing & PyTorch Tensor display canvas (no moc needed!).
class LiTorchCanvas : public QWidget {
public:
    LiTorchCanvas(int w, int h, QWidget* parent = nullptr)
        : QWidget(parent), image_(w, h, QImage::Format_RGBA8888) {
        image_.fill(QColor(24, 24, 36));
        setMinimumSize(64, 64);
        setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
        resize(w, h);
        setMouseTracking(true);
        setFocusPolicy(Qt::StrongFocus);
    }

    QSize sizeHint() const override { return image_.size(); }

    void set_keep_aspect(bool keep) {
        keep_aspect_ = keep;
        update();
    }

    QImage& image() { return image_; }
    const QImage& image() const { return image_; }

    void set_image(QImage img) {
        image_ = std::move(img);
        update();
    }

    void clear(const QColor& col) {
        image_.fill(col);
        update();
    }

    void set_on_press(std::shared_ptr<CallbackSlot> cb) { on_press_ = std::move(cb); }
    void set_on_move(std::shared_ptr<CallbackSlot> cb) { on_move_ = std::move(cb); }
    void set_on_release(std::shared_ptr<CallbackSlot> cb) { on_release_ = std::move(cb); }
    void set_on_wheel(std::shared_ptr<CallbackSlot> cb) { on_wheel_ = std::move(cb); }
    void set_on_key_press(std::shared_ptr<CallbackSlot> cb) { on_key_press_ = std::move(cb); }
    void set_on_key_release(std::shared_ptr<CallbackSlot> cb) { on_key_release_ = std::move(cb); }

protected:
    QRect target_rect() const {
        if (!keep_aspect_ || image_.isNull() || width() <= 0 || height() <= 0) {
            return rect();
        }
        QSize fitted = image_.size().scaled(size(), Qt::KeepAspectRatio);
        int x = (width() - fitted.width()) / 2;
        int y = (height() - fitted.height()) / 2;
        return QRect(x, y, fitted.width(), fitted.height());
    }

    void paintEvent(QPaintEvent*) override {
        QPainter p(this);
        QRect dst = target_rect();
        if (keep_aspect_ && dst != rect()) {
            p.fillRect(rect(), QColor(5, 7, 15));
        }
        bool scaled = (dst.size() != image_.size());
        p.setRenderHint(QPainter::SmoothPixmapTransform, keep_aspect_ && scaled);
        p.drawImage(dst, image_);
    }

    // Map widget coordinates to backing image coordinates.
    std::pair<double, double> map_pos(const QPointF& pos) const {
        QRect dst = target_rect();
        double sx = dst.width() > 0 ? static_cast<double>(image_.width()) / dst.width() : 1.0;
        double sy = dst.height() > 0 ? static_cast<double>(image_.height()) / dst.height() : 1.0;
        return {(pos.x() - dst.x()) * sx, (pos.y() - dst.y()) * sy};
    }

    void mousePressEvent(QMouseEvent* ev) override {
        setFocus();
        if (on_press_) {
            auto [x, y] = map_pos(ev->position());
            on_press_->invoke({Val::make_float(x), Val::make_float(y),
                               Val::make_int(static_cast<int64_t>(ev->button()))});
        }
        QWidget::mousePressEvent(ev);
    }

    void mouseMoveEvent(QMouseEvent* ev) override {
        if (on_move_) {
            auto [x, y] = map_pos(ev->position());
            on_move_->invoke({Val::make_float(x), Val::make_float(y),
                              Val::make_int(static_cast<int64_t>(ev->buttons()))});
        }
        QWidget::mouseMoveEvent(ev);
    }

    void mouseReleaseEvent(QMouseEvent* ev) override {
        if (on_release_) {
            auto [x, y] = map_pos(ev->position());
            on_release_->invoke({Val::make_float(x), Val::make_float(y),
                                 Val::make_int(static_cast<int64_t>(ev->button()))});
        }
        QWidget::mouseReleaseEvent(ev);
    }

    void wheelEvent(QWheelEvent* ev) override {
        if (on_wheel_) {
            auto [x, y] = map_pos(ev->position());
            double dy = static_cast<double>(ev->angleDelta().y());
            if (dy == 0.0 && !ev->pixelDelta().isNull()) {
                dy = static_cast<double>(ev->pixelDelta().y()) * 2.0;
            }
            double dx = static_cast<double>(ev->angleDelta().x());
            if (dx == 0.0 && !ev->pixelDelta().isNull()) {
                dx = static_cast<double>(ev->pixelDelta().x()) * 2.0;
            }
            on_wheel_->invoke({Val::make_float(x), Val::make_float(y),
                               Val::make_float(dy), Val::make_float(dx)});
            ev->accept();
            return;
        }
        QWidget::wheelEvent(ev);
    }

    void keyPressEvent(QKeyEvent* ev) override {
        if (ev->isAutoRepeat()) {
            ev->accept();
            return;
        }
        if (on_key_press_) {
            on_key_press_->invoke({make_symbol(qt_key_to_name(ev->key(), ev->text()))});
            ev->accept();
            return;
        }
        QWidget::keyPressEvent(ev);
    }

    void keyReleaseEvent(QKeyEvent* ev) override {
        if (ev->isAutoRepeat()) {
            ev->accept();
            return;
        }
        if (on_key_release_) {
            on_key_release_->invoke({make_symbol(qt_key_to_name(ev->key(), ev->text()))});
            ev->accept();
            return;
        }
        QWidget::keyReleaseEvent(ev);
    }

private:
    QImage image_;
    bool keep_aspect_ = false;
    std::shared_ptr<CallbackSlot> on_press_;
    std::shared_ptr<CallbackSlot> on_move_;
    std::shared_ptr<CallbackSlot> on_release_;
    std::shared_ptr<CallbackSlot> on_wheel_;
    std::shared_ptr<CallbackSlot> on_key_press_;
    std::shared_ptr<CallbackSlot> on_key_release_;
};

// Convert a PyTorch Tensor ([H,W], [H,W,1], [H,W,3], [H,W,4], [1,H,W], or [3,H,W]) into QImage.
QImage tensor_to_qimage(const torch::Tensor& input, bool auto_scale) {
    torch::Tensor t = input.detach().cpu();
    if (t.dim() == 2) {
        t = t.unsqueeze(2);  // [H, W, 1]
    } else if (t.dim() == 3) {
        // Detect CHW format when first dim is 1, 3, or 4 and last dim is not
        if ((t.size(0) == 1 || t.size(0) == 3 || t.size(0) == 4) &&
            !(t.size(2) == 1 || t.size(2) == 3 || t.size(2) == 4)) {
            t = t.permute({1, 2, 0});
        }
    } else {
        throw LispError("qt-canvas-set-tensor!: expected 2D or 3D tensor, got " +
                        std::to_string(t.dim()) + "D");
    }

    int64_t h = t.size(0);
    int64_t w = t.size(1);
    int64_t c = t.size(2);
    if (c != 1 && c != 3 && c != 4) {
        throw LispError("qt-canvas-set-tensor!: expected 1, 3, or 4 channels, got " + std::to_string(c));
    }

    if (t.scalar_type() != torch::kUInt8) {
        t = t.to(torch::kFloat32);
        if (auto_scale) {
            double mn = t.min().item<double>();
            double mx = t.max().item<double>();
            if (mx > mn) {
                t = (t - mn) / (mx - mn);
            } else {
                t = torch::zeros_like(t);
            }
        }
        t = torch::clamp(t * 255.0, 0.0, 255.0).to(torch::kUInt8);
    }

    if (c == 1) {
        t = t.repeat({1, 1, 3});
        c = 3;
    }
    if (c == 3) {
        torch::Tensor alpha = torch::full({h, w, 1}, 255, torch::kUInt8);
        t = torch::cat({t, alpha}, 2);
    }
    t = t.contiguous();

    QImage img(static_cast<int>(w), static_cast<int>(h), QImage::Format_RGBA8888);
    const uint8_t* src = t.data_ptr<uint8_t>();
    int64_t row_bytes = w * 4;
    for (int y = 0; y < static_cast<int>(h); ++y) {
        std::memcpy(img.scanLine(y), src + y * row_bytes, static_cast<size_t>(row_bytes));
    }
    return img;
}

// ==================== Lisp / LiTorch Syntax Highlighter & Code Editor ====================

class LispSyntaxHighlighter : public QSyntaxHighlighter {
public:
    explicit LispSyntaxHighlighter(QTextDocument* doc) : QSyntaxHighlighter(doc) {
        setPalette("#c678dd", "#61afef", "#e5c07b", "#d19a66",
                   "#56b6c2", "#e06c75", "#98c379", "#636d83");
    }

    void setPalette(const QString& kw_c, const QString& builtin_c,
                    const QString& type_c, const QString& num_c,
                    const QString& sym_c, const QString& colon_c,
                    const QString& str_c, const QString& cmt_c) {
        rules_.clear();

        QTextCharFormat kw_fmt;
        kw_fmt.setForeground(QColor(kw_c));
        kw_fmt.setFontWeight(QFont::Bold);

        QTextCharFormat builtin_fmt;
        builtin_fmt.setForeground(QColor(builtin_c));

        QTextCharFormat type_fmt;
        type_fmt.setForeground(QColor(type_c));

        QTextCharFormat num_fmt;
        num_fmt.setForeground(QColor(num_c));

        QTextCharFormat sym_fmt;
        sym_fmt.setForeground(QColor(sym_c));

        QTextCharFormat colon_fmt;
        colon_fmt.setForeground(QColor(colon_c));
        colon_fmt.setFontWeight(QFont::Bold);

        QTextCharFormat str_fmt;
        str_fmt.setForeground(QColor(str_c));

        QTextCharFormat cmt_fmt;
        cmt_fmt.setForeground(QColor(cmt_c));
        cmt_fmt.setFontItalic(true);

        // Keywords & special forms
        const QStringList kws = {
            "define", "define-class", "define-method", "define-macro", "define-native",
            "define-native-module", "define-native-autograd", "lambda", "let", "let\\*",
            "if", "cond", "else", "when", "unless", "case", "begin", "set!", "setq",
            "for", "for\\*", "while", "and", "or", "not", "quote", "quasiquote",
            "import", "from-import", "load", "export", "no-grad", "try", "catch",
            "fields", "constructor", "method", "super", "self", "assert", "break", "dwim"
        };
        for (const auto& kw : kws) {
            rules_.push_back({QRegularExpression(QString("(?<=[\\s(\\[])%1(?=[\\s)\\]\\n]|$)").arg(kw)), kw_fmt});
        }
        // PyTorch / nnlib / optim prefixes
        rules_.push_back({QRegularExpression("(?<=[\\s(\\[])(tensor-[a-zA-Z0-9_?!-]+|nn-[a-zA-Z0-9_?!-]+|optim-[a-zA-Z0-9_?!-]+|linalg-[a-zA-Z0-9_?!-]+|fft-[a-zA-Z0-9_?!-]+|torch-[a-zA-Z0-9_?!-]+)"), builtin_fmt});
        // PascalCase classes (Module, Linear, Conv2d, Window, ...)
        rules_.push_back({QRegularExpression("(?<=[\\s(\\[])[A-Z][A-Za-z0-9_]*(?=[\\s)\\]\\n\\.]|$)"), type_fmt});
        // Booleans & numbers
        rules_.push_back({QRegularExpression("(?<=[\\s(\\[])#[tf](?=[\\s)\\]\\n]|$)"), num_fmt});
        rules_.push_back({QRegularExpression("(?<=[\\s(\\[,])-?[0-9]+(\\.[0-9]+)?([eE][+-]?[0-9]+)?(?=[\\s)\\]\\n,]|$)"), num_fmt});
        // Quoted symbols & colon meta-commands
        rules_.push_back({QRegularExpression("'[A-Za-z0-9_?!+\\-*/<>=.:]+"), sym_fmt});
        rules_.push_back({QRegularExpression("(?<=^|[\\s(\\[])(:[A-Za-z0-9_?!-]+)"), colon_fmt});
        // Strings & line comments (applied last so they override keywords inside strings/comments)
        rules_.push_back({QRegularExpression("\"([^\"\\\\]|\\\\.)*\""), str_fmt});
        rules_.push_back({QRegularExpression(";[^\\n]*"), cmt_fmt});

        rehighlight();
    }

protected:
    void highlightBlock(const QString& text) override {
        for (const auto& r : rules_) {
            auto it = r.re.globalMatch(text);
            while (it.hasNext()) {
                auto m = it.next();
                setFormat(m.capturedStart(), m.capturedLength(), r.fmt);
            }
        }
    }

private:
    struct Rule { QRegularExpression re; QTextCharFormat fmt; };
    std::vector<Rule> rules_;
};

class LiTorchCodeEditor : public QPlainTextEdit {
public:
    std::shared_ptr<CallbackSlot> on_key_cb;
    std::shared_ptr<CallbackSlot> on_cursor_cb;
    std::shared_ptr<CallbackSlot> on_change_cb;

    explicit LiTorchCodeEditor(bool show_line_nums = true, bool lisp_hl = true, QWidget* parent = nullptr)
        : QPlainTextEdit(parent), show_line_numbers_(show_line_nums) {
        QFont f = QFontDatabase::systemFont(QFontDatabase::FixedFont);
        f.setPointSize(11);
        f.setStyleHint(QFont::TypeWriter);
        f.setFixedPitch(true);
        setFont(f);
        setTabStopDistance(QFontMetricsF(f).horizontalAdvance(' ') * 2.0);
        setLineWrapMode(QPlainTextEdit::NoWrap);

        gutter_ = new Gutter(this);
        if (lisp_hl) {
            highlighter_ = new LispSyntaxHighlighter(document());
        }

        connect(this, &QPlainTextEdit::blockCountChanged, this, [this](int) { updateGutterWidth(); });
        connect(this, &QPlainTextEdit::updateRequest, this, [this](const QRect& rect, int dy) {
            if (dy) gutter_->scroll(0, dy);
            else gutter_->update(0, rect.y(), gutter_->width(), rect.height());
            if (rect.contains(viewport()->rect())) updateGutterWidth();
        });
        connect(this, &QPlainTextEdit::cursorPositionChanged, this, [this]() {
            updateExtraHighlights();
            if (on_cursor_cb) {
                QTextCursor c = textCursor();
                on_cursor_cb->invoke({Val::make_int(c.position()),
                                      Val::make_int(c.blockNumber() + 1),
                                      Val::make_int(c.positionInBlock() + 1)});
            }
        });
        connect(this, &QPlainTextEdit::textChanged, this, [this]() {
            if (on_change_cb) on_change_cb->invoke({});
        });

        updateGutterWidth();
        updateExtraHighlights();
    }

    void setShowLineNumbers(bool on) {
        show_line_numbers_ = on;
        gutter_->setVisible(on);
        updateGutterWidth();
    }

    void setFontSizePt(int pt) {
        QFont f = font();
        f.setPointSize(std::max(6, std::min(48, pt)));
        setFont(f);
        setTabStopDistance(QFontMetricsF(f).horizontalAdvance(' ') * 2.0);
        updateGutterWidth();
        gutter_->update();
    }

    void setEditorFont(const QString& family, int pt) {
        int target_pt = pt > 0 ? std::max(6, std::min(48, pt)) : font().pointSize();
        QFont f;
        if (family.isEmpty() || (family == "Monospace" && !QFontDatabase::hasFamily(family))) {
            f = QFontDatabase::systemFont(QFontDatabase::FixedFont);
            f.setPointSize(target_pt);
        } else {
            f = QFont(family, target_pt);
        }
        f.setStyleHint(QFont::TypeWriter);
        f.setFixedPitch(true);
        setFont(f);
        setTabStopDistance(QFontMetricsF(f).horizontalAdvance(' ') * 2.0);
        updateGutterWidth();
        gutter_->update();
    }

    QString fontFamily() const { return font().family(); }
    int fontSizePt() const { return font().pointSize(); }

    void setEditorColors(const QColor& gutterBg, const QColor& gutterBorder,
                         const QColor& gutterFg, const QColor& gutterActiveFg,
                         const QColor& curLineBg, const QColor& parenMatchBg,
                         const QColor& parenMatchFg) {
        gutter_bg_        = gutterBg;
        gutter_border_    = gutterBorder;
        gutter_fg_        = gutterFg;
        gutter_active_fg_ = gutterActiveFg;
        cur_line_bg_      = curLineBg;
        paren_match_bg_   = parenMatchBg;
        paren_match_fg_   = parenMatchFg;
        gutter_->update();
        updateExtraHighlights();
    }

    void setSyntaxColors(const QString& kw_c, const QString& builtin_c,
                         const QString& type_c, const QString& num_c,
                         const QString& sym_c, const QString& colon_c,
                         const QString& str_c, const QString& cmt_c) {
        if (highlighter_) {
            highlighter_->setPalette(kw_c, builtin_c, type_c, num_c, sym_c, colon_c, str_c, cmt_c);
        }
    }

    int gutterWidth() const {
        if (!show_line_numbers_) return 0;
        int digits = 1;
        int mx = std::max(1, blockCount());
        while (mx >= 10) { mx /= 10; ++digits; }
        return 14 + fontMetrics().horizontalAdvance(QLatin1Char('9')) * std::max(3, digits);
    }

    void paintGutter(QPaintEvent* ev) {
        if (!show_line_numbers_) return;
        QPainter p(gutter_);
        p.fillRect(ev->rect(), gutter_bg_);
        p.setPen(gutter_border_);
        p.drawLine(gutter_->width() - 1, ev->rect().top(), gutter_->width() - 1, ev->rect().bottom());

        QTextBlock block = firstVisibleBlock();
        int blockNum = block.blockNumber();
        int top = qRound(blockBoundingGeometry(block).translated(contentOffset()).top());
        int bottom = top + qRound(blockBoundingRect(block).height());
        int curBlock = textCursor().blockNumber();

        while (block.isValid() && top <= ev->rect().bottom()) {
            if (block.isVisible() && bottom >= ev->rect().top()) {
                p.setPen(blockNum == curBlock ? gutter_active_fg_ : gutter_fg_);
                p.drawText(0, top, gutter_->width() - 7, fontMetrics().height(),
                           Qt::AlignRight, QString::number(blockNum + 1));
            }
            block = block.next();
            top = bottom;
            bottom = top + qRound(blockBoundingRect(block).height());
            ++blockNum;
        }
    }

protected:
    void resizeEvent(QResizeEvent* e) override {
        QPlainTextEdit::resizeEvent(e);
        QRect cr = contentsRect();
        gutter_->setGeometry(QRect(cr.left(), cr.top(), gutterWidth(), cr.height()));
    }

    void keyPressEvent(QKeyEvent* e) override {
        if (on_key_cb) {
            auto mods = e->modifiers();
            bool ctrl  = (mods & Qt::ControlModifier) != 0;
            bool alt   = (mods & Qt::AltModifier) != 0;
            bool shift = (mods & Qt::ShiftModifier) != 0;
            bool consumed = on_key_cb->invoke_bool({
                Val::make_int(e->key()),
                make_string(e->text().toStdString()),
                Val::make_bool(ctrl),
                Val::make_bool(alt),
                Val::make_bool(shift)
            });
            if (consumed) {
                e->accept();
                return;
            }
        }
        QPlainTextEdit::keyPressEvent(e);
    }

private:
    class Gutter : public QWidget {
    public:
        explicit Gutter(LiTorchCodeEditor* ed) : QWidget(ed), ed_(ed) {}
        QSize sizeHint() const override { return QSize(ed_->gutterWidth(), 0); }
    protected:
        void paintEvent(QPaintEvent* ev) override { ed_->paintGutter(ev); }
    private:
        LiTorchCodeEditor* ed_;
    };

    void updateGutterWidth() {
        setViewportMargins(gutterWidth(), 0, 0, 0);
    }

    static int findMatchingParen(const QString& txt, int pos, QChar openC, QChar closeC, bool forward) {
        int n = txt.size();
        int depth = 0;
        bool inStr = false;
        if (forward) {
            for (int i = pos; i < n; ++i) {
                QChar c = txt[i];
                if (c == '"' && (i == 0 || txt[i - 1] != '\\')) inStr = !inStr;
                if (inStr) continue;
                if (c == openC) ++depth;
                else if (c == closeC) { --depth; if (depth == 0) return i; }
            }
        } else {
            for (int i = pos; i >= 0; --i) {
                QChar c = txt[i];
                if (c == '"' && (i == 0 || txt[i - 1] != '\\')) inStr = !inStr;
                if (inStr) continue;
                if (c == closeC) ++depth;
                else if (c == openC) { --depth; if (depth == 0) return i; }
            }
        }
        return -1;
    }

    void updateExtraHighlights() {
        QList<QTextEdit::ExtraSelection> extra;
        // 1. Subtle current-line highlight
        if (!isReadOnly()) {
            QTextEdit::ExtraSelection lineSel;
            lineSel.format.setBackground(cur_line_bg_);
            lineSel.format.setProperty(QTextFormat::FullWidthSelection, true);
            lineSel.cursor = textCursor();
            lineSel.cursor.clearSelection();
            extra.append(lineSel);
        }
        // 2. Live matching parenthesis / bracket highlight
        QString txt = toPlainText();
        int pos = textCursor().position();
        int checkPos = -1;
        QChar ch;
        if (pos > 0 && pos - 1 < txt.size() && (txt[pos - 1] == ')' || txt[pos - 1] == ']')) {
            checkPos = pos - 1;
            ch = txt[checkPos];
        } else if (pos < txt.size() && (txt[pos] == '(' || txt[pos] == '[')) {
            checkPos = pos;
            ch = txt[checkPos];
        }
        if (checkPos >= 0) {
            int match = -1;
            if (ch == '(') match = findMatchingParen(txt, checkPos, '(', ')', true);
            else if (ch == '[') match = findMatchingParen(txt, checkPos, '[', ']', true);
            else if (ch == ')') match = findMatchingParen(txt, checkPos, '(', ')', false);
            else if (ch == ']') match = findMatchingParen(txt, checkPos, '[', ']', false);

            QColor bg = (match >= 0) ? paren_match_bg_ : QColor("#5e242a");
            QColor fg = (match >= 0) ? paren_match_fg_ : QColor("#ff6b6b");
            auto addCharSel = [&](int idx) {
                QTextEdit::ExtraSelection s;
                s.format.setBackground(bg);
                s.format.setForeground(fg);
                s.format.setFontWeight(QFont::Bold);
                QTextCursor c = textCursor();
                c.setPosition(idx);
                c.setPosition(idx + 1, QTextCursor::KeepAnchor);
                s.cursor = c;
                extra.append(s);
            };
            addCharSel(checkPos);
            if (match >= 0) addCharSel(match);
        }
        setExtraSelections(extra);
    }

    bool show_line_numbers_ = true;
    Gutter* gutter_ = nullptr;
    LispSyntaxHighlighter* highlighter_ = nullptr;
    QColor gutter_bg_{"#181c24"};
    QColor gutter_border_{"#2c323f"};
    QColor gutter_fg_{"#5c6370"};
    QColor gutter_active_fg_{"#e5c07b"};
    QColor cur_line_bg_{"#232834"};
    QColor paren_match_bg_{"#2c4f5e"};
    QColor paren_match_fg_{"#61efce"};
};

}  // namespace

}  // namespace litorch_qt

extern "C" LITORCH_EXPORT void litorch_init(litorch::EnvObj* env) {
    using namespace litorch;
    using namespace litorch_qt;

    auto def = [&](const char* name, BuiltinFn fn) {
        litorch::ffi::register_raw(env, name, std::move(fn));
    };

    // ==================== Application ====================
    def("qt-init", [](const std::vector<Val>&, EnvObj*) -> Val {
        ensure_app();
        return Val::make_bool(true);
    });
    def("qt-running?", [](const std::vector<Val>&, EnvObj*) -> Val {
        return Val::make_bool(g_app_running);
    });
    def("qt-run", [](const std::vector<Val>&, EnvObj*) -> Val {
        if (g_app_running) return Val::make_int(0);
        struct RunGuard {
            bool& flag;
            ~RunGuard() { flag = false; }
        } guard{g_app_running};
        g_app_running = true;
        return Val::make_int(ensure_app()->exec());
    });
    def("qt-quit", [](const std::vector<Val>&, EnvObj*) -> Val {
        if (g_app) g_app->quit();
        return Val::make_void();
    });
    def("qt-process-events", [](const std::vector<Val>&, EnvObj*) -> Val {
        if (g_app) g_app->processEvents(QEventLoop::AllEvents);
        return Val::make_void();
    });

    // ==================== Base Widget ====================
    def("qt-widget-new", [](const std::vector<Val>&, EnvObj*) -> Val {
        ensure_app();
        return wrap_qobj(new QWidget(), "QWidget");
    });
    def("qt-widget-show", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* w = unwrap_qobj<QWidget>(args.at(0), "qt-widget-show");
        w->show();
        if (w->isWindow() && QGuiApplication::platformName() != "offscreen") {
            w->raise();
            w->activateWindow();
        }
        qt_pump_events();
        return Val::make_void();
    });
    def("qt-widget-hide", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QWidget>(args.at(0), "qt-widget-hide")->hide();
        return Val::make_void();
    });
    def("qt-widget-close", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(unwrap_qobj<QWidget>(args.at(0), "qt-widget-close")->close());
    });
    def("qt-widget-visible?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(unwrap_qobj<QWidget>(args.at(0), "qt-widget-visible?")->isVisible());
    });
    def("qt-widget-set-title!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QWidget>(args.at(0), "qt-widget-set-title!")
            ->setWindowTitle(QString::fromStdString(args.at(1).as_string()->value()));
        return Val::make_void();
    });
    def("qt-widget-set-icon!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QWidget>(args.at(0), "qt-widget-set-icon!")
            ->setWindowIcon(QIcon(QString::fromStdString(args.at(1).as_string()->value())));
        return Val::make_void();
    });
    def("qt-app-set-icon!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        ensure_app();
        QApplication::setWindowIcon(QIcon(QString::fromStdString(args.at(0).as_string()->value())));
        return Val::make_void();
    });
    def("qt-widget-title", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return make_string(unwrap_qobj<QWidget>(args.at(0), "qt-widget-title")->windowTitle().toStdString());
    });
    def("qt-widget-resize!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QWidget>(args.at(0), "qt-widget-resize!")
            ->resize(static_cast<int>(args.at(1).as_number()), static_cast<int>(args.at(2).as_number()));
        return Val::make_void();
    });
    def("qt-widget-width", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(unwrap_qobj<QWidget>(args.at(0), "qt-widget-width")->width());
    });
    def("qt-widget-height", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(unwrap_qobj<QWidget>(args.at(0), "qt-widget-height")->height());
    });
    def("qt-widget-set-min-size!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QWidget>(args.at(0), "qt-widget-set-min-size!")
            ->setMinimumSize(static_cast<int>(args.at(1).as_number()), static_cast<int>(args.at(2).as_number()));
        return Val::make_void();
    });
    def("qt-widget-set-fixed-size!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QWidget>(args.at(0), "qt-widget-set-fixed-size!")
            ->setFixedSize(static_cast<int>(args.at(1).as_number()), static_cast<int>(args.at(2).as_number()));
        return Val::make_void();
    });
    def("qt-widget-set-enabled!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QWidget>(args.at(0), "qt-widget-set-enabled!")->setEnabled(args.at(1).is_truthy());
        return Val::make_void();
    });
    def("qt-widget-enabled?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(unwrap_qobj<QWidget>(args.at(0), "qt-widget-enabled?")->isEnabled());
    });
    def("qt-widget-set-tooltip!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QWidget>(args.at(0), "qt-widget-set-tooltip!")
            ->setToolTip(QString::fromStdString(args.at(1).as_string()->value()));
        return Val::make_void();
    });
    def("qt-widget-set-style!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QWidget>(args.at(0), "qt-widget-set-style!")
            ->setStyleSheet(QString::fromStdString(args.at(1).as_string()->value()));
        return Val::make_void();
    });
    def("qt-widget-set-layout!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* w = unwrap_qobj<QWidget>(args.at(0), "qt-widget-set-layout!");
        auto* l = unwrap_qobj<QLayout>(args.at(1), "qt-widget-set-layout!");
        w->setLayout(l);
        return Val::make_void();
    });
    def("qt-widget-update!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QWidget>(args.at(0), "qt-widget-update!")->update();
        return Val::make_void();
    });
    def("qt-widget-set-focus!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QWidget>(args.at(0), "qt-widget-set-focus!")->setFocus();
        return Val::make_void();
    });

    // ==================== Layouts ====================
    def("qt-vbox-new", [](const std::vector<Val>&, EnvObj*) -> Val {
        ensure_app();
        return wrap_qobj(new QVBoxLayout(), "QVBoxLayout");
    });
    def("qt-hbox-new", [](const std::vector<Val>&, EnvObj*) -> Val {
        ensure_app();
        return wrap_qobj(new QHBoxLayout(), "QHBoxLayout");
    });
    def("qt-grid-new", [](const std::vector<Val>&, EnvObj*) -> Val {
        ensure_app();
        return wrap_qobj(new QGridLayout(), "QGridLayout");
    });
    def("qt-layout-add-widget!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* l = unwrap_qobj<QLayout>(args.at(0), "qt-layout-add-widget!");
        auto* w = unwrap_qobj<QWidget>(args.at(1), "qt-layout-add-widget!");
        if (auto* box = qobject_cast<QBoxLayout*>(l)) {
            int stretch = (args.size() >= 3) ? static_cast<int>(args[2].as_number()) : 0;
            box->addWidget(w, stretch);
        } else {
            l->addWidget(w);
        }
        return Val::make_void();
    });
    def("qt-layout-add-layout!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* box = unwrap_qobj<QBoxLayout>(args.at(0), "qt-layout-add-layout!");
        auto* child = unwrap_qobj<QLayout>(args.at(1), "qt-layout-add-layout!");
        int stretch = (args.size() >= 3) ? static_cast<int>(args[2].as_number()) : 0;
        box->addLayout(child, stretch);
        return Val::make_void();
    });
    def("qt-layout-add-stretch!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* box = unwrap_qobj<QBoxLayout>(args.at(0), "qt-layout-add-stretch!");
        int stretch = (args.size() >= 2) ? static_cast<int>(args[1].as_number()) : 1;
        box->addStretch(stretch);
        return Val::make_void();
    });
    def("qt-grid-add-widget!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* g = unwrap_qobj<QGridLayout>(args.at(0), "qt-grid-add-widget!");
        auto* w = unwrap_qobj<QWidget>(args.at(1), "qt-grid-add-widget!");
        int row = static_cast<int>(args.at(2).as_number());
        int col = static_cast<int>(args.at(3).as_number());
        int rspan = (args.size() >= 5) ? static_cast<int>(args[4].as_number()) : 1;
        int cspan = (args.size() >= 6) ? static_cast<int>(args[5].as_number()) : 1;
        g->addWidget(w, row, col, rspan, cspan);
        return Val::make_void();
    });
    def("qt-layout-set-spacing!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QLayout>(args.at(0), "qt-layout-set-spacing!")->setSpacing(static_cast<int>(args.at(1).as_number()));
        return Val::make_void();
    });
    def("qt-layout-set-margins!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* l = unwrap_qobj<QLayout>(args.at(0), "qt-layout-set-margins!");
        if (args.size() == 2) {
            int m = static_cast<int>(args[1].as_number());
            l->setContentsMargins(m, m, m, m);
        } else {
            l->setContentsMargins(static_cast<int>(args.at(1).as_number()),
                                  static_cast<int>(args.at(2).as_number()),
                                  static_cast<int>(args.at(3).as_number()),
                                  static_cast<int>(args.at(4).as_number()));
        }
        return Val::make_void();
    });

    // ==================== Label ====================
    def("qt-label-new", [](const std::vector<Val>& args, EnvObj*) -> Val {
        ensure_app();
        QString txt = args.empty() ? QString() : QString::fromStdString(args[0].to_display());
        return wrap_qobj(new QLabel(txt), "QLabel");
    });
    def("qt-label-set-text!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QLabel>(args.at(0), "qt-label-set-text!")
            ->setText(QString::fromStdString(args.at(1).to_display()));
        return Val::make_void();
    });
    def("qt-label-text", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return make_string(unwrap_qobj<QLabel>(args.at(0), "qt-label-text")->text().toStdString());
    });

    // ==================== Button ====================
    def("qt-button-new", [](const std::vector<Val>& args, EnvObj*) -> Val {
        ensure_app();
        QString txt = args.empty() ? QString() : QString::fromStdString(args[0].to_display());
        return wrap_qobj(new QPushButton(txt), "QPushButton");
    });
    def("qt-button-set-text!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QPushButton>(args.at(0), "qt-button-set-text!")
            ->setText(QString::fromStdString(args.at(1).to_display()));
        return Val::make_void();
    });
    def("qt-button-text", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return make_string(unwrap_qobj<QPushButton>(args.at(0), "qt-button-text")->text().toStdString());
    });
    def("qt-button-on-click!", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        auto* btn = unwrap_qobj<QPushButton>(args.at(0), "qt-button-on-click!");
        auto slot = std::make_shared<CallbackSlot>(args.at(1), call_env);
        QObject::connect(btn, &QPushButton::clicked, btn, [slot](bool) {
            slot->invoke({});
        });
        return Val::make_void();
    });
    def("qt-button-click!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QPushButton>(args.at(0), "qt-button-click!")->click();
        return Val::make_void();
    });

    // ==================== LineEdit ====================
    def("qt-line-edit-new", [](const std::vector<Val>& args, EnvObj*) -> Val {
        ensure_app();
        QString txt = args.empty() ? QString() : QString::fromStdString(args[0].to_display());
        return wrap_qobj(new QLineEdit(txt), "QLineEdit");
    });
    def("qt-line-edit-text", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return make_string(unwrap_qobj<QLineEdit>(args.at(0), "qt-line-edit-text")->text().toStdString());
    });
    def("qt-line-edit-set-text!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QLineEdit>(args.at(0), "qt-line-edit-set-text!")
            ->setText(QString::fromStdString(args.at(1).to_display()));
        return Val::make_void();
    });
    def("qt-line-edit-set-placeholder!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QLineEdit>(args.at(0), "qt-line-edit-set-placeholder!")
            ->setPlaceholderText(QString::fromStdString(args.at(1).to_display()));
        return Val::make_void();
    });
    def("qt-line-edit-on-change!", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        auto* ed = unwrap_qobj<QLineEdit>(args.at(0), "qt-line-edit-on-change!");
        auto slot = std::make_shared<CallbackSlot>(args.at(1), call_env);
        QObject::connect(ed, &QLineEdit::textChanged, ed, [slot](const QString& s) {
            slot->invoke({make_string(s.toStdString())});
        });
        return Val::make_void();
    });
    def("qt-line-edit-on-return!", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        auto* ed = unwrap_qobj<QLineEdit>(args.at(0), "qt-line-edit-on-return!");
        auto slot = std::make_shared<CallbackSlot>(args.at(1), call_env);
        QObject::connect(ed, &QLineEdit::returnPressed, ed, [slot]() {
            slot->invoke({});
        });
        return Val::make_void();
    });

    // ==================== TextEdit ====================
    def("qt-text-edit-new", [](const std::vector<Val>& args, EnvObj*) -> Val {
        ensure_app();
        auto* te = new QTextEdit();
        if (!args.empty()) te->setPlainText(QString::fromStdString(args[0].to_display()));
        return wrap_qobj(te, "QTextEdit");
    });
    def("qt-text-edit-text", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return make_string(unwrap_qobj<QTextEdit>(args.at(0), "qt-text-edit-text")->toPlainText().toStdString());
    });
    def("qt-text-edit-set-text!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QTextEdit>(args.at(0), "qt-text-edit-set-text!")
            ->setPlainText(QString::fromStdString(args.at(1).to_display()));
        return Val::make_void();
    });
    def("qt-text-edit-append!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QTextEdit>(args.at(0), "qt-text-edit-append!")
            ->append(QString::fromStdString(args.at(1).to_display()));
        return Val::make_void();
    });
    def("qt-text-edit-set-readonly!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QTextEdit>(args.at(0), "qt-text-edit-set-readonly!")->setReadOnly(args.at(1).is_truthy());
        return Val::make_void();
    });

    // ==================== CheckBox ====================
    def("qt-checkbox-new", [](const std::vector<Val>& args, EnvObj*) -> Val {
        ensure_app();
        QString txt = args.empty() ? QString() : QString::fromStdString(args[0].to_display());
        return wrap_qobj(new QCheckBox(txt), "QCheckBox");
    });
    def("qt-checkbox-checked?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(unwrap_qobj<QCheckBox>(args.at(0), "qt-checkbox-checked?")->isChecked());
    });
    def("qt-checkbox-set-checked!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QCheckBox>(args.at(0), "qt-checkbox-set-checked!")->setChecked(args.at(1).is_truthy());
        return Val::make_void();
    });
    def("qt-checkbox-on-toggle!", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        auto* cb = unwrap_qobj<QCheckBox>(args.at(0), "qt-checkbox-on-toggle!");
        auto slot = std::make_shared<CallbackSlot>(args.at(1), call_env);
        QObject::connect(cb, &QCheckBox::toggled, cb, [slot](bool checked) {
            slot->invoke({Val::make_bool(checked)});
        });
        return Val::make_void();
    });

    // ==================== Slider ====================
    def("qt-slider-new", [](const std::vector<Val>& args, EnvObj*) -> Val {
        ensure_app();
        Qt::Orientation orient = Qt::Horizontal;
        if (!args.empty() && args[0].is_symbol() && args[0].as_symbol()->name() == "vertical") {
            orient = Qt::Vertical;
        }
        return wrap_qobj(new QSlider(orient), "QSlider");
    });
    def("qt-slider-set-range!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QSlider>(args.at(0), "qt-slider-set-range!")
            ->setRange(static_cast<int>(args.at(1).as_number()), static_cast<int>(args.at(2).as_number()));
        return Val::make_void();
    });
    def("qt-slider-value", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(unwrap_qobj<QSlider>(args.at(0), "qt-slider-value")->value());
    });
    def("qt-slider-set-value!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QSlider>(args.at(0), "qt-slider-set-value!")
            ->setValue(static_cast<int>(args.at(1).as_number()));
        return Val::make_void();
    });
    def("qt-slider-on-change!", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        auto* sl = unwrap_qobj<QSlider>(args.at(0), "qt-slider-on-change!");
        auto slot = std::make_shared<CallbackSlot>(args.at(1), call_env);
        QObject::connect(sl, &QSlider::valueChanged, sl, [slot](int val) {
            slot->invoke({Val::make_int(val)});
        });
        return Val::make_void();
    });

    // ==================== SpinBox (Double) ====================
    def("qt-spinbox-new", [](const std::vector<Val>&, EnvObj*) -> Val {
        ensure_app();
        return wrap_qobj(new QDoubleSpinBox(), "QDoubleSpinBox");
    });
    def("qt-spinbox-set-range!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QDoubleSpinBox>(args.at(0), "qt-spinbox-set-range!")
            ->setRange(args.at(1).as_number(), args.at(2).as_number());
        return Val::make_void();
    });
    def("qt-spinbox-set-step!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QDoubleSpinBox>(args.at(0), "qt-spinbox-set-step!")->setSingleStep(args.at(1).as_number());
        return Val::make_void();
    });
    def("qt-spinbox-set-decimals!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QDoubleSpinBox>(args.at(0), "qt-spinbox-set-decimals!")
            ->setDecimals(static_cast<int>(args.at(1).as_int()));
        return Val::make_void();
    });
    def("qt-spinbox-value", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_float(unwrap_qobj<QDoubleSpinBox>(args.at(0), "qt-spinbox-value")->value());
    });
    def("qt-spinbox-set-value!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QDoubleSpinBox>(args.at(0), "qt-spinbox-set-value!")->setValue(args.at(1).as_number());
        return Val::make_void();
    });
    def("qt-spinbox-on-change!", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        auto* sb = unwrap_qobj<QDoubleSpinBox>(args.at(0), "qt-spinbox-on-change!");
        auto slot = std::make_shared<CallbackSlot>(args.at(1), call_env);
        QObject::connect(sb, QOverload<double>::of(&QDoubleSpinBox::valueChanged), sb, [slot](double v) {
            slot->invoke({Val::make_float(v)});
        });
        return Val::make_void();
    });

    // ==================== ProgressBar ====================
    def("qt-progress-new", [](const std::vector<Val>&, EnvObj*) -> Val {
        ensure_app();
        return wrap_qobj(new QProgressBar(), "QProgressBar");
    });
    def("qt-progress-set-range!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QProgressBar>(args.at(0), "qt-progress-set-range!")
            ->setRange(static_cast<int>(args.at(1).as_number()), static_cast<int>(args.at(2).as_number()));
        return Val::make_void();
    });
    def("qt-progress-set-value!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QProgressBar>(args.at(0), "qt-progress-set-value!")
            ->setValue(static_cast<int>(args.at(1).as_number()));
        return Val::make_void();
    });
    def("qt-progress-value", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(unwrap_qobj<QProgressBar>(args.at(0), "qt-progress-value")->value());
    });

    // ==================== ComboBox ====================
    def("qt-combo-new", [](const std::vector<Val>&, EnvObj*) -> Val {
        ensure_app();
        return wrap_qobj(new QComboBox(), "QComboBox");
    });
    def("qt-combo-add-item!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QComboBox>(args.at(0), "qt-combo-add-item!")
            ->addItem(QString::fromStdString(args.at(1).to_display()));
        return Val::make_void();
    });
    def("qt-combo-current-index", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(unwrap_qobj<QComboBox>(args.at(0), "qt-combo-current-index")->currentIndex());
    });
    def("qt-combo-current-text", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return make_string(unwrap_qobj<QComboBox>(args.at(0), "qt-combo-current-text")->currentText().toStdString());
    });
    def("qt-combo-set-current-index!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QComboBox>(args.at(0), "qt-combo-set-current-index!")
            ->setCurrentIndex(static_cast<int>(args.at(1).as_number()));
        return Val::make_void();
    });
    def("qt-combo-on-change!", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        auto* cb = unwrap_qobj<QComboBox>(args.at(0), "qt-combo-on-change!");
        auto slot = std::make_shared<CallbackSlot>(args.at(1), call_env);
        QObject::connect(cb, QOverload<int>::of(&QComboBox::currentIndexChanged), cb, [slot, cb](int idx) {
            slot->invoke({Val::make_int(idx), make_string(cb->currentText().toStdString())});
        });
        return Val::make_void();
    });

    // ==================== Canvas & PyTorch Tensor Display ====================
    def("qt-canvas-new", [](const std::vector<Val>& args, EnvObj*) -> Val {
        ensure_app();
        int w = (args.size() >= 1) ? static_cast<int>(args[0].as_number()) : 320;
        int h = (args.size() >= 2) ? static_cast<int>(args[1].as_number()) : 240;
        return wrap_qobj(new LiTorchCanvas(w, h), "LiTorchCanvas");
    });
    def("qt-canvas-set-keep-aspect!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* c = static_cast<LiTorchCanvas*>(unwrap_qobj<QWidget>(args.at(0), "qt-canvas-set-keep-aspect!"));
        c->set_keep_aspect(args.at(1).is_truthy());
        return Val::make_void();
    });
    def("qt-canvas-clear!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* c = static_cast<LiTorchCanvas*>(unwrap_qobj<QWidget>(args.at(0), "qt-canvas-clear!"));
        QColor col = (args.size() >= 2) ? parse_color(args[1], QColor(24, 24, 36)) : QColor(24, 24, 36);
        c->clear(col);
        return Val::make_void();
    });
    def("qt-canvas-draw-line!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* c = static_cast<LiTorchCanvas*>(unwrap_qobj<QWidget>(args.at(0), "qt-canvas-draw-line!"));
        QPainter p(&c->image());
        p.setRenderHint(QPainter::Antialiasing, true);
        QColor col = (args.size() >= 6) ? parse_color(args[5], Qt::white) : Qt::white;
        double lw = (args.size() >= 7) ? args[6].as_number() : 1.5;
        p.setPen(QPen(col, lw));
        p.drawLine(QPointF(args.at(1).as_number(), args.at(2).as_number()),
                   QPointF(args.at(3).as_number(), args.at(4).as_number()));
        c->update();
        return Val::make_void();
    });
    def("qt-canvas-draw-rect!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* c = static_cast<LiTorchCanvas*>(unwrap_qobj<QWidget>(args.at(0), "qt-canvas-draw-rect!"));
        QPainter p(&c->image());
        p.setRenderHint(QPainter::Antialiasing, true);
        QColor fill = (args.size() >= 6) ? parse_color(args[5], Qt::transparent) : Qt::transparent;
        QColor stroke = (args.size() >= 7) ? parse_color(args[6], Qt::white) : Qt::white;
        double lw = (args.size() >= 8) ? args[7].as_number() : 1.5;
        p.setBrush(fill == Qt::transparent ? QBrush(Qt::NoBrush) : QBrush(fill));
        p.setPen(stroke == Qt::transparent ? QPen(Qt::NoPen) : QPen(stroke, lw));
        p.drawRect(QRectF(args.at(1).as_number(), args.at(2).as_number(),
                          args.at(3).as_number(), args.at(4).as_number()));
        c->update();
        return Val::make_void();
    });
    def("qt-canvas-draw-circle!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* c = static_cast<LiTorchCanvas*>(unwrap_qobj<QWidget>(args.at(0), "qt-canvas-draw-circle!"));
        QPainter p(&c->image());
        p.setRenderHint(QPainter::Antialiasing, true);
        double cx = args.at(1).as_number();
        double cy = args.at(2).as_number();
        double r = args.at(3).as_number();
        QColor fill = (args.size() >= 5) ? parse_color(args[4], Qt::transparent) : Qt::transparent;
        QColor stroke = (args.size() >= 6) ? parse_color(args[5], Qt::white) : Qt::white;
        double lw = (args.size() >= 7) ? args[6].as_number() : 1.5;
        p.setBrush(fill == Qt::transparent ? QBrush(Qt::NoBrush) : QBrush(fill));
        p.setPen(stroke == Qt::transparent ? QPen(Qt::NoPen) : QPen(stroke, lw));
        p.drawEllipse(QPointF(cx, cy), r, r);
        c->update();
        return Val::make_void();
    });
    def("qt-canvas-draw-text!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* c = static_cast<LiTorchCanvas*>(unwrap_qobj<QWidget>(args.at(0), "qt-canvas-draw-text!"));
        QPainter p(&c->image());
        p.setRenderHint(QPainter::Antialiasing, true);
        double x = args.at(1).as_number();
        double y = args.at(2).as_number();
        QString txt = QString::fromStdString(args.at(3).to_display());
        QColor col = (args.size() >= 5) ? parse_color(args[4], Qt::white) : Qt::white;
        int pt = (args.size() >= 6) ? static_cast<int>(args[5].as_number()) : 12;
        QFont f = p.font();
        f.setPointSize(pt);
        p.setFont(f);
        p.setPen(col);
        p.drawText(QPointF(x, y), txt);
        c->update();
        return Val::make_void();
    });
    def("qt-canvas-draw-polyline!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* c = static_cast<LiTorchCanvas*>(unwrap_qobj<QWidget>(args.at(0), "qt-canvas-draw-polyline!"));
        auto pts = list_to_vec(args.at(1), "qt-canvas-draw-polyline!");
        if (pts.size() < 2) return Val::make_void();
        QPainter p(&c->image());
        p.setRenderHint(QPainter::Antialiasing, true);
        QColor col = (args.size() >= 3) ? parse_color(args[2], Qt::cyan) : Qt::cyan;
        double lw = (args.size() >= 4) ? args[3].as_number() : 2.0;
        p.setPen(QPen(col, lw));
        QPainterPath path;
        for (size_t i = 0; i < pts.size(); ++i) {
            auto xy = list_to_vec(pts[i], "polyline point");
            if (xy.size() != 2) throw LispError("qt-canvas-draw-polyline!: each point must be (x y)");
            QPointF pt(xy[0].as_number(), xy[1].as_number());
            if (i == 0) path.moveTo(pt);
            else path.lineTo(pt);
        }
        p.drawPath(path);
        c->update();
        return Val::make_void();
    });
    def("qt-canvas-draw-polygon!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* c = static_cast<LiTorchCanvas*>(unwrap_qobj<QWidget>(args.at(0), "qt-canvas-draw-polygon!"));
        auto pts = list_to_vec(args.at(1), "qt-canvas-draw-polygon!");
        if (pts.size() < 3) return Val::make_void();
        QPolygonF poly;
        poly.reserve(static_cast<int>(pts.size()));
        for (const auto& pt : pts) {
            auto xy = list_to_vec(pt, "polygon point");
            if (xy.size() != 2) throw LispError("qt-canvas-draw-polygon!: each point must be (x y)");
            poly << QPointF(xy[0].as_number(), xy[1].as_number());
        }
        QPainter p(&c->image());
        p.setRenderHint(QPainter::Antialiasing, true);
        QColor fill = (args.size() >= 3) ? parse_color(args[2], Qt::transparent) : Qt::transparent;
        QColor stroke = (args.size() >= 4) ? parse_color(args[3], Qt::white) : Qt::white;
        double lw = (args.size() >= 5) ? args[4].as_number() : 1.5;
        p.setBrush(fill == Qt::transparent ? QBrush(Qt::NoBrush) : QBrush(fill));
        p.setPen(stroke == Qt::transparent ? QPen(Qt::NoPen) : QPen(stroke, lw));
        p.drawPolygon(poly);
        c->update();
        return Val::make_void();
    });
    def("qt-canvas-set-tensor!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* c = static_cast<LiTorchCanvas*>(unwrap_qobj<QWidget>(args.at(0), "qt-canvas-set-tensor!"));
        const auto& t = args.at(1).as_tensor()->tensor();
        bool auto_scale = (args.size() >= 3) ? args[2].is_truthy() : false;
        c->set_image(tensor_to_qimage(t, auto_scale));
        return Val::make_void();
    });
    def("qt-canvas-save!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* c = static_cast<LiTorchCanvas*>(unwrap_qobj<QWidget>(args.at(0), "qt-canvas-save!"));
        return Val::make_bool(c->image().save(QString::fromStdString(args.at(1).as_string()->value())));
    });
    def("qt-canvas->image", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* c = static_cast<LiTorchCanvas*>(unwrap_qobj<QWidget>(args.at(0), "qt-canvas->image"));
        return wrap_qimage(c->image().copy());
    });
    // (qt-canvas-draw-image! canvas img x y [w h] [angle-deg] [opacity] [smooth?])
    def("qt-canvas-draw-image!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* c = static_cast<LiTorchCanvas*>(unwrap_qobj<QWidget>(args.at(0), "qt-canvas-draw-image!"));
        const QImage& src = unwrap_qimage(args.at(1), "qt-canvas-draw-image!");
        double x = args.at(2).as_number();
        double y = args.at(3).as_number();
        double w = (args.size() >= 5 && args[4].is_number()) ? args[4].as_number() : static_cast<double>(src.width());
        double h = (args.size() >= 6 && args[5].is_number()) ? args[5].as_number() : static_cast<double>(src.height());
        double angle = (args.size() >= 7 && args[6].is_number()) ? args[6].as_number() : 0.0;
        double opacity = (args.size() >= 8 && args[7].is_number()) ? args[7].as_number() : 1.0;
        bool smooth = (args.size() >= 9) ? args[8].is_truthy() : true;
        blit_qimage(c->image(), src, QRectF(0, 0, src.width(), src.height()),
                    QRectF(x, y, w, h), angle, opacity, smooth);
        c->update();
        return Val::make_void();
    });
    // (qt-canvas-draw-sprite! canvas sheet sx sy sw sh dx dy [dw dh] [angle-deg] [opacity] [smooth?])
    def("qt-canvas-draw-sprite!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* c = static_cast<LiTorchCanvas*>(unwrap_qobj<QWidget>(args.at(0), "qt-canvas-draw-sprite!"));
        const QImage& sheet = unwrap_qimage(args.at(1), "qt-canvas-draw-sprite!");
        double sx = args.at(2).as_number();
        double sy = args.at(3).as_number();
        double sw = args.at(4).as_number();
        double sh = args.at(5).as_number();
        double dx = args.at(6).as_number();
        double dy = args.at(7).as_number();
        double dw = (args.size() >= 9 && args[8].is_number()) ? args[8].as_number() : sw;
        double dh = (args.size() >= 10 && args[9].is_number()) ? args[9].as_number() : sh;
        double angle = (args.size() >= 11 && args[10].is_number()) ? args[10].as_number() : 0.0;
        double opacity = (args.size() >= 12 && args[11].is_number()) ? args[11].as_number() : 1.0;
        bool smooth = (args.size() >= 13) ? args[12].is_truthy() : true;
        blit_qimage(c->image(), sheet, QRectF(sx, sy, sw, sh),
                    QRectF(dx, dy, dw, dh), angle, opacity, smooth);
        c->update();
        return Val::make_void();
    });
    // (qt-canvas-draw-tensor! canvas t x y [w h] [auto-scale?] [angle-deg] [opacity] [smooth?])
    def("qt-canvas-draw-tensor!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* c = static_cast<LiTorchCanvas*>(unwrap_qobj<QWidget>(args.at(0), "qt-canvas-draw-tensor!"));
        if (!args.at(1).is_tensor()) throw LispError("qt-canvas-draw-tensor!: expected tensor");
        bool auto_scale = (args.size() >= 7) ? args[6].is_truthy() : false;
        QImage src = tensor_to_qimage(args.at(1).as_tensor()->tensor(), auto_scale);
        double x = args.at(2).as_number();
        double y = args.at(3).as_number();
        double w = (args.size() >= 5 && args[4].is_number()) ? args[4].as_number() : static_cast<double>(src.width());
        double h = (args.size() >= 6 && args[5].is_number()) ? args[5].as_number() : static_cast<double>(src.height());
        double angle = (args.size() >= 8 && args[7].is_number()) ? args[7].as_number() : 0.0;
        double opacity = (args.size() >= 9 && args[8].is_number()) ? args[8].as_number() : 1.0;
        bool smooth = (args.size() >= 10) ? args[9].is_truthy() : true;
        blit_qimage(c->image(), src, QRectF(0, 0, src.width(), src.height()),
                    QRectF(x, y, w, h), angle, opacity, smooth);
        c->update();
        return Val::make_void();
    });

    // ==================== Image / Sprite ====================
    def("qt-image-new", [](const std::vector<Val>& args, EnvObj*) -> Val {
        int w = static_cast<int>(args.at(0).as_number());
        int h = static_cast<int>(args.at(1).as_number());
        if (w <= 0 || h <= 0) throw LispError("qt-image-new: width and height must be positive");
        QImage img(w, h, QImage::Format_RGBA8888);
        QColor fill = (args.size() >= 3) ? parse_color(args[2], Qt::transparent) : Qt::transparent;
        img.fill(fill);
        return wrap_qimage(std::move(img));
    });
    def("qt-image-load", [](const std::vector<Val>& args, EnvObj*) -> Val {
        std::string path = args.at(0).as_string()->value();
        QImage img(QString::fromStdString(path));
        if (img.isNull()) {
            throw LispError("qt-image-load: failed to load image from '" + path + "'");
        }
        return wrap_qimage(img.convertToFormat(QImage::Format_RGBA8888));
    });
    def("qt-image-from-tensor", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.at(0).is_tensor()) throw LispError("qt-image-from-tensor: expected tensor");
        bool auto_scale = (args.size() >= 2) ? args[1].is_truthy() : false;
        return wrap_qimage(tensor_to_qimage(args.at(0).as_tensor()->tensor(), auto_scale));
    });
    def("qt-image->tensor", [](const std::vector<Val>& args, EnvObj*) -> Val {
        const QImage& img = unwrap_qimage(args.at(0), "qt-image->tensor");
        return make_tensor(qimage_to_tensor(img));
    });
    def("qt-image-save!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        const QImage& img = unwrap_qimage(args.at(0), "qt-image-save!");
        return Val::make_bool(img.save(QString::fromStdString(args.at(1).as_string()->value())));
    });
    def("qt-image-width", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(unwrap_qimage(args.at(0), "qt-image-width").width());
    });
    def("qt-image-height", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_int(unwrap_qimage(args.at(0), "qt-image-height").height());
    });
    def("qt-image-crop", [](const std::vector<Val>& args, EnvObj*) -> Val {
        const QImage& img = unwrap_qimage(args.at(0), "qt-image-crop");
        int x = static_cast<int>(args.at(1).as_number());
        int y = static_cast<int>(args.at(2).as_number());
        int w = static_cast<int>(args.at(3).as_number());
        int h = static_cast<int>(args.at(4).as_number());
        return wrap_qimage(img.copy(x, y, w, h).convertToFormat(QImage::Format_RGBA8888));
    });
    def("qt-image-scale", [](const std::vector<Val>& args, EnvObj*) -> Val {
        const QImage& img = unwrap_qimage(args.at(0), "qt-image-scale");
        int w = static_cast<int>(args.at(1).as_number());
        int h = static_cast<int>(args.at(2).as_number());
        bool smooth = (args.size() >= 4) ? args[3].is_truthy() : true;
        return wrap_qimage(img.scaled(w, h, Qt::IgnoreAspectRatio,
                                      smooth ? Qt::SmoothTransformation : Qt::FastTransformation)
                               .convertToFormat(QImage::Format_RGBA8888));
    });
    def("qt-image-flip", [](const std::vector<Val>& args, EnvObj*) -> Val {
        const QImage& img = unwrap_qimage(args.at(0), "qt-image-flip");
        bool horiz = (args.size() >= 2) ? args[1].is_truthy() : true;
        bool vert = (args.size() >= 3) ? args[2].is_truthy() : false;
#if QT_VERSION >= QT_VERSION_CHECK(6, 9, 0)
        Qt::Orientations orient;
        if (horiz) orient |= Qt::Horizontal;
        if (vert) orient |= Qt::Vertical;
        return wrap_qimage(img.flipped(orient).convertToFormat(QImage::Format_RGBA8888));
#else
        return wrap_qimage(img.mirrored(horiz, vert).convertToFormat(QImage::Format_RGBA8888));
#endif
    });
    def("qt-image-rotate", [](const std::vector<Val>& args, EnvObj*) -> Val {
        const QImage& img = unwrap_qimage(args.at(0), "qt-image-rotate");
        double angle = args.at(1).as_number();
        bool smooth = (args.size() >= 3) ? args[2].is_truthy() : true;
        QTransform tf;
        tf.rotate(angle);
        return wrap_qimage(img.transformed(tf, smooth ? Qt::SmoothTransformation : Qt::FastTransformation)
                               .convertToFormat(QImage::Format_RGBA8888));
    });
    def("qt-image-clear!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        QImage& img = unwrap_qimage(args.at(0), "qt-image-clear!");
        QColor fill = (args.size() >= 2) ? parse_color(args[1], Qt::transparent) : Qt::transparent;
        img.fill(fill);
        return Val::make_void();
    });
    def("qt-image-draw-line!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        draw_line_on_image(unwrap_qimage(args.at(0), "qt-image-draw-line!"), args, 1);
        return Val::make_void();
    });
    def("qt-image-draw-rect!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        draw_rect_on_image(unwrap_qimage(args.at(0), "qt-image-draw-rect!"), args, 1);
        return Val::make_void();
    });
    def("qt-image-draw-circle!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        draw_circle_on_image(unwrap_qimage(args.at(0), "qt-image-draw-circle!"), args, 1);
        return Val::make_void();
    });
    def("qt-image-draw-polygon!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        draw_polygon_on_image(unwrap_qimage(args.at(0), "qt-image-draw-polygon!"), args, 1);
        return Val::make_void();
    });
    def("qt-image-draw-text!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        draw_text_on_image(unwrap_qimage(args.at(0), "qt-image-draw-text!"), args, 1);
        return Val::make_void();
    });
    def("qt-image-draw-image!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        QImage& dst = unwrap_qimage(args.at(0), "qt-image-draw-image!");
        const QImage& src = unwrap_qimage(args.at(1), "qt-image-draw-image!");
        double x = args.at(2).as_number();
        double y = args.at(3).as_number();
        double w = (args.size() >= 5 && args[4].is_number()) ? args[4].as_number() : static_cast<double>(src.width());
        double h = (args.size() >= 6 && args[5].is_number()) ? args[5].as_number() : static_cast<double>(src.height());
        double angle = (args.size() >= 7 && args[6].is_number()) ? args[6].as_number() : 0.0;
        double opacity = (args.size() >= 8 && args[7].is_number()) ? args[7].as_number() : 1.0;
        bool smooth = (args.size() >= 9) ? args[8].is_truthy() : true;
        blit_qimage(dst, src, QRectF(0, 0, src.width(), src.height()),
                    QRectF(x, y, w, h), angle, opacity, smooth);
        return Val::make_void();
    });
    def("qt-canvas-on-mouse-press!", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        auto* c = static_cast<LiTorchCanvas*>(unwrap_qobj<QWidget>(args.at(0), "qt-canvas-on-mouse-press!"));
        c->set_on_press(std::make_shared<CallbackSlot>(args.at(1), call_env));
        return Val::make_void();
    });
    def("qt-canvas-on-mouse-move!", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        auto* c = static_cast<LiTorchCanvas*>(unwrap_qobj<QWidget>(args.at(0), "qt-canvas-on-mouse-move!"));
        c->set_on_move(std::make_shared<CallbackSlot>(args.at(1), call_env));
        return Val::make_void();
    });
    def("qt-canvas-on-mouse-release!", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        auto* c = static_cast<LiTorchCanvas*>(unwrap_qobj<QWidget>(args.at(0), "qt-canvas-on-mouse-release!"));
        c->set_on_release(std::make_shared<CallbackSlot>(args.at(1), call_env));
        return Val::make_void();
    });
    def("qt-canvas-on-wheel!", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        auto* c = static_cast<LiTorchCanvas*>(unwrap_qobj<QWidget>(args.at(0), "qt-canvas-on-wheel!"));
        c->set_on_wheel(std::make_shared<CallbackSlot>(args.at(1), call_env));
        return Val::make_void();
    });
    def("qt-canvas-on-key-press!", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        auto* c = static_cast<LiTorchCanvas*>(unwrap_qobj<QWidget>(args.at(0), "qt-canvas-on-key-press!"));
        c->set_on_key_press(std::make_shared<CallbackSlot>(args.at(1), call_env));
        return Val::make_void();
    });
    def("qt-canvas-on-key-release!", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        auto* c = static_cast<LiTorchCanvas*>(unwrap_qobj<QWidget>(args.at(0), "qt-canvas-on-key-release!"));
        c->set_on_key_release(std::make_shared<CallbackSlot>(args.at(1), call_env));
        return Val::make_void();
    });

    // ==================== Timer ====================
    def("qt-timer-new", [](const std::vector<Val>&, EnvObj*) -> Val {
        ensure_app();
        return wrap_qobj(new QTimer(g_app), "QTimer");
    });
    def("qt-timer-start!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QTimer>(args.at(0), "qt-timer-start!")->start(static_cast<int>(args.at(1).as_number()));
        return Val::make_void();
    });
    def("qt-timer-stop!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QTimer>(args.at(0), "qt-timer-stop!")->stop();
        return Val::make_void();
    });
    def("qt-timer-active?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return Val::make_bool(unwrap_qobj<QTimer>(args.at(0), "qt-timer-active?")->isActive());
    });
    def("qt-timer-set-single-shot!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        unwrap_qobj<QTimer>(args.at(0), "qt-timer-set-single-shot!")->setSingleShot(args.at(1).is_truthy());
        return Val::make_void();
    });
    def("qt-timer-on-timeout!", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        auto* t = unwrap_qobj<QTimer>(args.at(0), "qt-timer-on-timeout!");
        auto slot = std::make_shared<CallbackSlot>(args.at(1), call_env);
        QObject::connect(t, &QTimer::timeout, t, [slot]() {
            slot->invoke({});
        });
        return Val::make_void();
    });

    // ==================== Dialogs ====================
    def("qt-message-box", [](const std::vector<Val>& args, EnvObj*) -> Val {
        ensure_app();
        QWidget* parent = args.at(0).is_pointer() ? unwrap_qobj<QWidget>(args[0], "qt-message-box") : nullptr;
        QMessageBox::information(parent,
                                 QString::fromStdString(args.at(1).to_display()),
                                 QString::fromStdString(args.at(2).to_display()));
        return Val::make_void();
    });
    def("qt-file-dialog-open", [](const std::vector<Val>& args, EnvObj*) -> Val {
        ensure_app();
        QWidget* parent = args.at(0).is_pointer() ? unwrap_qobj<QWidget>(args[0], "qt-file-dialog-open") : nullptr;
        QString title = (args.size() >= 2) ? QString::fromStdString(args[1].to_display()) : "Open File";
        QString filter = (args.size() >= 3) ? QString::fromStdString(args[2].to_display()) : "";
        QString res = QFileDialog::getOpenFileName(parent, title, "", filter);
        return res.isEmpty() ? Val::nil() : make_string(res.toStdString());
    });
    def("qt-file-dialog-save", [](const std::vector<Val>& args, EnvObj*) -> Val {
        ensure_app();
        QWidget* parent = args.at(0).is_pointer() ? unwrap_qobj<QWidget>(args[0], "qt-file-dialog-save") : nullptr;
        QString title = (args.size() >= 2) ? QString::fromStdString(args[1].to_display()) : "Save File";
        QString filter = (args.size() >= 3) ? QString::fromStdString(args[2].to_display()) : "";
        QString res = QFileDialog::getSaveFileName(parent, title, "", filter);
        return res.isEmpty() ? Val::nil() : make_string(res.toStdString());
    });

    // ==================== Widget Screenshot & Stdout Capture ====================
    def("qt-widget-save-screenshot!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* w = unwrap_qobj<QWidget>(args.at(0), "qt-widget-save-screenshot!");
        bool ok = w->grab().save(QString::fromStdString(args.at(1).to_display()));
        return Val::make_bool(ok);
    });
    def("qt-global-env", [env](const std::vector<Val>&, EnvObj* call_env) -> Val {
        EnvObj* root = call_env ? call_env : env;
        while (root && root->parent()) root = root->parent();
        return Val::borrow(root);
    });
    def("qt-capture-stdout-call", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        std::ostringstream oss;
        auto* old_cout = std::cout.rdbuf(oss.rdbuf());
        try {
            Val res = apply_proc(args.at(0), {}, call_env);
            std::cout.flush();
            std::cout.rdbuf(old_cout);
            return vec_to_list({Val::make_bool(true), std::move(res), make_string(oss.str())});
        } catch (const std::exception& e) {
            std::cout.flush();
            std::cout.rdbuf(old_cout);
            return vec_to_list({Val::make_bool(false), make_string(e.what()), make_string(oss.str())});
        }
    });

    // ==================== Splitter ====================
    def("qt-splitter-new", [](const std::vector<Val>& args, EnvObj*) -> Val {
        ensure_app();
        Qt::Orientation orient = Qt::Horizontal;
        if (!args.empty() && args[0].is_symbol() && args[0].as_symbol()->name() == "vertical") {
            orient = Qt::Vertical;
        }
        return wrap_qobj(new QSplitter(orient), "QSplitter");
    });
    def("qt-splitter-add!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* sp = unwrap_qobj<QSplitter>(args.at(0), "qt-splitter-add!");
        auto* w = unwrap_qobj<QWidget>(args.at(1), "qt-splitter-add!");
        sp->addWidget(w);
        return Val::make_void();
    });
    def("qt-splitter-set-sizes!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* sp = unwrap_qobj<QSplitter>(args.at(0), "qt-splitter-set-sizes!");
        auto xs = list_to_vec(args.at(1), "qt-splitter-set-sizes!");
        QList<int> sizes;
        for (const auto& v : xs) sizes.append(static_cast<int>(v.as_number()));
        sp->setSizes(sizes);
        return Val::make_void();
    });

    // ==================== CodeEditor (QPlainTextEdit + Gutter + Lisp Highlighter) ====================
    def("qt-code-editor-new", [](const std::vector<Val>& args, EnvObj*) -> Val {
        ensure_app();
        bool show_nums = (args.size() >= 1) ? args[0].is_truthy() : true;
        bool lisp_hl   = (args.size() >= 2) ? args[1].is_truthy() : true;
        return wrap_qobj(new LiTorchCodeEditor(show_nums, lisp_hl), "LiTorchCodeEditor");
    });
    def("qt-code-editor-text", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-text"));
        return make_string(ed->toPlainText().toStdString());
    });
    def("qt-code-editor-set-text!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-set-text!"));
        ed->setPlainText(QString::fromStdString(args.at(1).to_display()));
        return Val::make_void();
    });
    def("qt-code-editor-append!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-append!"));
        ed->appendPlainText(QString::fromStdString(args.at(1).to_display()));
        return Val::make_void();
    });
    def("qt-code-editor-clear!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-clear!"));
        ed->clear();
        return Val::make_void();
    });
    def("qt-code-editor-set-readonly!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-set-readonly!"));
        ed->setReadOnly(args.at(1).is_truthy());
        return Val::make_void();
    });
    def("qt-code-editor-set-line-numbers!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-set-line-numbers!"));
        ed->setShowLineNumbers(args.at(1).is_truthy());
        return Val::make_void();
    });
    def("qt-code-editor-set-font-size!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-set-font-size!"));
        ed->setFontSizePt(static_cast<int>(args.at(1).as_int()));
        return Val::make_void();
    });
    def("qt-code-editor-set-font!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-set-font!"));
        QString fam = QString::fromStdString(args.at(1).to_display());
        int pt = (args.size() >= 3) ? static_cast<int>(args[2].as_int()) : -1;
        ed->setEditorFont(fam, pt);
        return Val::make_void();
    });
    def("qt-code-editor-font-family", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-font-family"));
        return make_string(ed->fontFamily().toStdString());
    });
    def("qt-code-editor-font-size", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-font-size"));
        return Val::make_int(ed->fontSizePt());
    });
    def("qt-code-editor-set-colors!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-set-colors!"));
        auto col = [&](size_t idx, const char* def_c) {
            return (idx < args.size()) ? QColor(QString::fromStdString(args[idx].to_display())) : QColor(def_c);
        };
        ed->setEditorColors(col(1, "#181c24"), col(2, "#2c323f"), col(3, "#5c6370"),
                            col(4, "#e5c07b"), col(5, "#232834"), col(6, "#2c4f5e"), col(7, "#61efce"));
        return Val::make_void();
    });
    def("qt-code-editor-set-syntax-colors!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-set-syntax-colors!"));
        auto str = [&](size_t idx, const char* def_c) {
            return (idx < args.size()) ? QString::fromStdString(args[idx].to_display()) : QString(def_c);
        };
        ed->setSyntaxColors(str(1, "#c678dd"), str(2, "#61afef"), str(3, "#e5c07b"),
                            str(4, "#d19a66"), str(5, "#56b6c2"), str(6, "#e06c75"),
                            str(7, "#98c379"), str(8, "#636d83"));
        return Val::make_void();
    });
    def("qt-list-monospace-fonts", [](const std::vector<Val>&, EnvObj*) -> Val {
        ensure_app();
        std::vector<Val> out;
        out.push_back(make_string("Monospace"));
        QStringList seen;
        seen << "Monospace";
        for (const QString& fam : QFontDatabase::families()) {
            if (QFontDatabase::isFixedPitch(fam) && !seen.contains(fam)) {
                seen << fam;
                out.push_back(make_string(fam.toStdString()));
            }
        }
        return vec_to_list(out);
    });
    def("qt-color-dialog", [](const std::vector<Val>& args, EnvObj*) -> Val {
        ensure_app();
        QWidget* parent = (!args.empty() && args[0].is_pointer())
            ? unwrap_qobj<QWidget>(args[0], "qt-color-dialog") : nullptr;
        QColor init = (args.size() >= 2) ? QColor(QString::fromStdString(args[1].to_display())) : QColor("#1e222a");
        QString title = (args.size() >= 3) ? QString::fromStdString(args[2].to_display()) : "Choose Color";
        QColor chosen = QColorDialog::getColor(init, parent, title);
        return chosen.isValid() ? make_string(chosen.name().toStdString()) : Val::nil();
    });
    def("qt-code-editor-set-wrap!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-set-wrap!"));
        ed->setLineWrapMode(args.at(1).is_truthy() ? QPlainTextEdit::WidgetWidth : QPlainTextEdit::NoWrap);
        return Val::make_void();
    });
    def("qt-code-editor-cursor-pos", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-cursor-pos"));
        return Val::make_int(ed->textCursor().position());
    });
    def("qt-code-editor-set-cursor-pos!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-set-cursor-pos!"));
        int pos = static_cast<int>(args.at(1).as_int());
        bool keep_anchor = (args.size() >= 3) ? args[2].is_truthy() : false;
        int len = ed->toPlainText().size();
        pos = std::max(0, std::min(pos, len));
        QTextCursor c = ed->textCursor();
        c.setPosition(pos, keep_anchor ? QTextCursor::KeepAnchor : QTextCursor::MoveAnchor);
        ed->setTextCursor(c);
        ed->ensureCursorVisible();
        return Val::make_void();
    });
    def("qt-code-editor-cursor-line", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-cursor-line"));
        return Val::make_int(ed->textCursor().blockNumber() + 1);
    });
    def("qt-code-editor-cursor-col", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-cursor-col"));
        return Val::make_int(ed->textCursor().positionInBlock() + 1);
    });
    def("qt-code-editor-selection-start", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-selection-start"));
        return Val::make_int(ed->textCursor().selectionStart());
    });
    def("qt-code-editor-selection-end", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-selection-end"));
        return Val::make_int(ed->textCursor().selectionEnd());
    });
    def("qt-code-editor-selected-text", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-selected-text"));
        QString s = ed->textCursor().selectedText();
        s.replace(QChar(0x2029), QLatin1Char('\n'));  // Qt uses U+2029 for paragraph separators
        return make_string(s.toStdString());
    });
    def("qt-code-editor-set-selection!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-set-selection!"));
        int len = ed->toPlainText().size();
        int a = std::max(0, std::min(static_cast<int>(args.at(1).as_int()), len));
        int b = std::max(0, std::min(static_cast<int>(args.at(2).as_int()), len));
        QTextCursor c = ed->textCursor();
        c.setPosition(a);
        c.setPosition(b, QTextCursor::KeepAnchor);
        ed->setTextCursor(c);
        ed->ensureCursorVisible();
        return Val::make_void();
    });
    def("qt-code-editor-insert!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-insert!"));
        ed->insertPlainText(QString::fromStdString(args.at(1).to_display()));
        return Val::make_void();
    });
    def("qt-code-editor-replace-range!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-replace-range!"));
        int len = ed->toPlainText().size();
        int a = std::max(0, std::min(static_cast<int>(args.at(1).as_int()), len));
        int b = std::max(0, std::min(static_cast<int>(args.at(2).as_int()), len));
        QTextCursor c = ed->textCursor();
        c.setPosition(a);
        c.setPosition(b, QTextCursor::KeepAnchor);
        c.insertText(QString::fromStdString(args.at(3).to_display()));
        ed->setTextCursor(c);
        return Val::make_void();
    });
    def("qt-code-editor-scroll-bottom!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-scroll-bottom!"));
        if (auto* sb = ed->verticalScrollBar()) sb->setValue(sb->maximum());
        return Val::make_void();
    });
    def("qt-code-editor-action!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-action!"));
        std::string act = args.at(1).to_display();
        if (act == "undo") ed->undo();
        else if (act == "redo") ed->redo();
        else if (act == "copy") ed->copy();
        else if (act == "cut") ed->cut();
        else if (act == "paste") ed->paste();
        else if (act == "select-all") ed->selectAll();
        return Val::make_void();
    });
    def("qt-code-editor-on-key-press!", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-on-key-press!"));
        ed->on_key_cb = std::make_shared<CallbackSlot>(args.at(1), call_env);
        return Val::make_void();
    });
    def("qt-code-editor-on-cursor-change!", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-on-cursor-change!"));
        ed->on_cursor_cb = std::make_shared<CallbackSlot>(args.at(1), call_env);
        return Val::make_void();
    });
    def("qt-code-editor-on-change!", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        auto* ed = static_cast<LiTorchCodeEditor*>(unwrap_qobj<QWidget>(args.at(0), "qt-code-editor-on-change!"));
        ed->on_change_cb = std::make_shared<CallbackSlot>(args.at(1), call_env);
        return Val::make_void();
    });

    // Automatically initialize QApplication & install the non-blocking REPL event hook on load!
    ensure_app();
}
