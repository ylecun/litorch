#include "litorch_ffi.hpp"
#include "eval.hpp"

#include <QApplication>
#include <QCheckBox>
#include <QColor>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFont>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QImage>
#include <QKeyEvent>
#include <QLabel>
#include <QLayout>
#include <QLineEdit>
#include <QMessageBox>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPen>
#include <QPointer>
#include <QPolygonF>
#include <QProgressBar>
#include <QPushButton>
#include <QSlider>
#include <QTextEdit>
#include <QTimer>
#include <QVBoxLayout>
#include <QWidget>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace litorch_qt {

using namespace litorch;

namespace {

// Safe guarded handle around QObject* so destroyed Qt widgets never dangle.
struct QtHandle {
    QPointer<QObject> obj;
    explicit QtHandle(QObject* p) : obj(p) {}
};

Val wrap_qobj(QObject* p, const char* tag) {
    auto* h = new QtHandle(p);
    return Val::adopt(new PointerObj(h, tag, [](void* raw) {
        delete static_cast<QtHandle*>(raw);
    }));
}

template <typename T>
T* unwrap_qobj(const Val& v, const char* ctx) {
    if (!v.is_pointer()) {
        throw LispError(std::string(ctx) + ": expected Qt handle pointer, got " + v.type_name());
    }
    auto* h = static_cast<QtHandle*>(v.as_pointer()->ptr());
    if (!h || h->obj.isNull()) {
        throw LispError(std::string(ctx) + ": Qt object has been destroyed or is null");
    }
    T* casted = qobject_cast<T*>(h->obj.data());
    if (!casted) {
        throw LispError(std::string(ctx) + ": Qt handle type mismatch");
    }
    return casted;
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
};

// Persistent QApplication singleton.
QApplication* g_app = nullptr;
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
            g_app = new QApplication(g_argc, g_argv);
            g_app->setQuitOnLastWindowClosed(true);
        }
        litorch::set_repl_event_hook(qt_pump_events);
    }
    return g_app;
}

QColor parse_color(const Val& v, const QColor& fallback = Qt::white) {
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
        resize(w, h);
        setMouseTracking(true);
        setFocusPolicy(Qt::StrongFocus);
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
    void set_on_key_press(std::shared_ptr<CallbackSlot> cb) { on_key_press_ = std::move(cb); }
    void set_on_key_release(std::shared_ptr<CallbackSlot> cb) { on_key_release_ = std::move(cb); }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter p(this);
        p.setRenderHint(QPainter::SmoothPixmapTransform, false);
        p.drawImage(rect(), image_);
    }

    // Map widget coordinates to backing image coordinates.
    std::pair<double, double> map_pos(const QPointF& pos) const {
        double sx = width() > 0 ? static_cast<double>(image_.width()) / width() : 1.0;
        double sy = height() > 0 ? static_cast<double>(image_.height()) / height() : 1.0;
        return {pos.x() * sx, pos.y() * sy};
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
    std::shared_ptr<CallbackSlot> on_press_;
    std::shared_ptr<CallbackSlot> on_move_;
    std::shared_ptr<CallbackSlot> on_release_;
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

}  // namespace

}  // namespace litorch_qt

extern "C" void litorch_init(litorch::EnvObj* env) {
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
    def("qt-run", [](const std::vector<Val>&, EnvObj*) -> Val {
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
        unwrap_qobj<QWidget>(args.at(0), "qt-widget-show")->show();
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

    // Automatically initialize QApplication & install the non-blocking REPL event hook on load!
    ensure_app();
}
