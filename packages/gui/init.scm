;; LiTorch Object-Oriented GUI Library (backed by Qt 6)
;;
;; Because loading liblitorch_qt.so automatically installs a non-blocking REPL
;; event hook, windows created from the interactive REPL are immediately live
;; and reactive without blocking the prompt. In standalone scripts, call
;; ((Application) 'run) at the end to keep the window open.

(try qt-init
     (catch _
       (ffi-load-extension (or (resolve-load-path "build/liblitorch_qt.so")
                               "build/liblitorch_qt.so"))))

(qt-init)

;; ==================== Application ====================

(define-class Application ()
  "Qt 6 application controller managing the GUI event loop."
  (method (run)
    "Enter the blocking Qt event loop until the last window closes."
    (qt-run))
  (method (quit)
    "Request the Qt event loop to exit."
    (qt-quit))
  (method (process-events)
    "Pump pending Qt GUI events immediately without blocking."
    (qt-process-events)))

;; ==================== Layouts ====================

(define-class Layout ()
  "Base layout manager arranging child Widgets and nested Layouts."
  (fields handle (items '()))
  (method (add item . rest)
    "Add a Widget or nested Layout with an optional stretch factor."
    (let ((stretch (if (null? rest) 0 (car rest))))
      (setq items (cons item items))
      (cond ((is-a? item Widget)
             (qt-layout-add-widget! handle (item 'handle) stretch))
            ((is-a? item Layout)
             (qt-layout-add-layout! handle (item 'handle) stretch))
            (else
             (error "Layout.add: expected Widget or Layout, got" item)))
      self))
  (method (add-stretch . rest)
    "Insert an expanding spacer with optional stretch weight (default 1)."
    (let ((s (if (null? rest) 1 (car rest))))
      (qt-layout-add-stretch! handle s)
      self))
  (method (set-spacing! px)
    "Set spacing in pixels between child items."
    (qt-layout-set-spacing! handle px)
    self)
  (method (set-margins! . args)
    "Set outer margins: (set-margins! all) or (set-margins! left top right bottom)."
    (apply qt-layout-set-margins! handle args)
    self))

(define-class VBox (Layout)
  "Vertical box layout stacking widgets top-to-bottom."
  (constructor widgets
    "Create a VBox, optionally adding initial widgets/layouts."
    (setq handle (qt-vbox-new))
    (for-each (lambda (w) (self 'add w)) widgets)))

(define-class HBox (Layout)
  "Horizontal box layout arranging widgets left-to-right."
  (constructor widgets
    "Create an HBox, optionally adding initial widgets/layouts."
    (setq handle (qt-hbox-new))
    (for-each (lambda (w) (self 'add w)) widgets)))

(define-class Grid (Layout)
  "2D grid layout placing widgets at explicit (row col [row-span col-span]) cells."
  (constructor ()
    "Create an empty Grid layout."
    (setq handle (qt-grid-new)))
  (method (add-at widget row col . rest)
    "Place widget at grid cell (row, col) with optional row-span and col-span."
    (setq items (cons widget items))
    (let ((rspan (if (>= (length rest) 1) (car rest) 1))
          (cspan (if (>= (length rest) 2) (cadr rest) 1)))
      (qt-grid-add-widget! handle (widget 'handle) row col rspan cspan)
      self)))

;; ==================== Base Widget & Window ====================

(define-class Widget ()
  "Base class for all Qt 6 GUI widgets."
  (fields handle (layout-ref '()))
  (constructor ()
    "Create a generic container Widget."
    (setq handle (qt-widget-new)))
  (method (show) "Show this widget on screen." (qt-widget-show handle) self)
  (method (hide) "Hide this widget." (qt-widget-hide handle) self)
  (method (close) "Close this widget." (qt-widget-close handle))
  (method (visible?) "Return #t if this widget is visible." (qt-widget-visible? handle))
  (method (set-title! t) "Set the window title string." (qt-widget-set-title! handle t) self)
  (method (set-icon! path) "Set the window icon from an image file path." (qt-widget-set-icon! handle path) self)
  (method (title) "Return the window title string." (qt-widget-title handle))
  (method (resize! w h) "Resize widget to (w, h) pixels." (qt-widget-resize! handle w h) self)
  (method (width) "Return current width in pixels." (qt-widget-width handle))
  (method (height) "Return current height in pixels." (qt-widget-height handle))
  (method (set-min-size! w h) "Set minimum (width, height) in pixels." (qt-widget-set-min-size! handle w h) self)
  (method (set-fixed-size! w h) "Fix widget size to (width, height) pixels." (qt-widget-set-fixed-size! handle w h) self)
  (method (set-enabled! b) "Enable or disable user interaction." (qt-widget-set-enabled! handle b) self)
  (method (enabled?) "Return #t if enabled." (qt-widget-enabled? handle))
  (method (set-tooltip! s) "Set hover tooltip text." (qt-widget-set-tooltip! handle s) self)
  (method (set-style! css) "Apply a Qt stylesheet (QSS) string." (qt-widget-set-style! handle css) self)
  (method (set-layout! lay)
    "Attach a Layout (VBox, HBox, Grid) to this widget."
    (setq layout-ref lay)
    (qt-widget-set-layout! handle (lay 'handle))
    self)
  (method (update!) "Schedule a repaint of this widget." (qt-widget-update! handle) self)
  (method (set-focus!) "Give keyboard focus to this widget." (qt-widget-set-focus! handle) self)
  (method (save-screenshot! path) "Grab a rendered PNG/JPG screenshot of this widget." (qt-widget-save-screenshot! handle path)))

(define-class Window (Widget)
  "Top-level application window with dialog helpers."
  (constructor args
    "Create a Window with optional (title) or (title width height)."
    (setq handle (qt-widget-new))
    (when (>= (length args) 1)
      (qt-widget-set-title! handle (car args)))
    (when (>= (length args) 3)
      (qt-widget-resize! handle (cadr args) (caddr args))))
  (method (message-box title text)
    "Show an informational modal dialog."
    (qt-message-box handle title text))
  (method (open-file-dialog . args)
    "Show a file open dialog, returning selected path string or ()."
    (apply qt-file-dialog-open handle args))
  (method (save-file-dialog . args)
    "Show a file save dialog, returning selected path string or ()."
    (apply qt-file-dialog-save handle args))
  (method (color-dialog . args)
    "Show a Qt color picker dialog `(win 'color-dialog initial-hex [title])`, returning \"#rrggbb\" or ()."
    (apply qt-color-dialog handle args)))

;; ==================== Standard Controls ====================

(define-class Label (Widget)
  "Non-editable text display widget."
  (constructor args
    "Create a Label with optional initial text."
    (setq handle (apply qt-label-new args)))
  (method (text) "Return label text." (qt-label-text handle))
  (method (set-text! s) "Set label text." (qt-label-set-text! handle s) self))

(define-class Button (Widget)
  "Clickable push button with Scheme closure callback."
  (constructor args
    "Create a Button with optional caption text."
    (setq handle (apply qt-button-new args)))
  (method (text) "Return button caption." (qt-button-text handle))
  (method (set-text! s) "Set button caption." (qt-button-set-text! handle s) self)
  (method (on-click cb) "Register 0-arg callback (lambda () ...) invoked when clicked." (qt-button-on-click! handle cb) self)
  (method (click!) "Programmatically trigger a button click." (qt-button-click! handle) self))

(define-class LineEdit (Widget)
  "Single-line text input field."
  (constructor args
    "Create a LineEdit with optional initial text."
    (setq handle (apply qt-line-edit-new args)))
  (method (text) "Return current input text." (qt-line-edit-text handle))
  (method (set-text! s) "Set input text." (qt-line-edit-set-text! handle s) self)
  (method (set-placeholder! s) "Set placeholder hint text." (qt-line-edit-set-placeholder! handle s) self)
  (method (on-change cb) "Register (lambda (text) ...) called when text changes." (qt-line-edit-on-change! handle cb) self)
  (method (on-return cb) "Register (lambda () ...) called when Return is pressed." (qt-line-edit-on-return! handle cb) self))

(define-class TextEdit (Widget)
  "Multi-line text editor or read-only log area."
  (constructor args
    "Create a TextEdit with optional initial text."
    (setq handle (apply qt-text-edit-new args)))
  (method (text) "Return full plain text content." (qt-text-edit-text handle))
  (method (set-text! s) "Replace text content." (qt-text-edit-set-text! handle s) self)
  (method (append! s) "Append a paragraph of text." (qt-text-edit-append! handle s) self)
  (method (set-readonly! b) "Set read-only mode (#t or #f)." (qt-text-edit-set-readonly! handle b) self))

(define-class Splitter (Widget)
  "Resizable horizontal or vertical split-pane container."
  (fields (children '()))
  (constructor args
    "Create a Splitter: `(Splitter ['horizontal|'vertical])`."
    (setq handle (apply qt-splitter-new args)))
  (method (add widget)
    "Add a child Widget to this splitter pane."
    (setq children (cons widget children))
    (qt-splitter-add! handle (widget 'handle))
    self)
  (method (set-sizes! sizes)
    "Set relative pixel sizes of splitter panes (list of ints)."
    (qt-splitter-set-sizes! handle sizes)
    self))

(define-class CodeEditor (Widget)
  "IDE code editor (`QPlainTextEdit`) with line-number gutter, Lisp syntax highlighting,
live matching parenthesis highlighting, and Scheme-interceptable key events (for Emacs/Standard modes)."
  (constructor args
    "Create a CodeEditor: `(CodeEditor [line-numbers?=#t] [lisp-highlight?=#t])`."
    (setq handle (apply qt-code-editor-new args)))
  (method (text) "Return full buffer text." (qt-code-editor-text handle))
  (method (set-text! s) "Replace full buffer text." (qt-code-editor-set-text! handle s) self)
  (method (append! s) "Append a line/paragraph of text." (qt-code-editor-append! handle s) self)
  (method (clear!) "Clear all text." (qt-code-editor-clear! handle) self)
  (method (set-readonly! b) "Enable or disable read-only mode." (qt-code-editor-set-readonly! handle b) self)
  (method (set-line-numbers! b) "Show or hide line-number gutter." (qt-code-editor-set-line-numbers! handle b) self)
  (method (set-font-size! pt) "Set monospace font size in points." (qt-code-editor-set-font-size! handle pt) self)
  (method (set-font! family . rest)
    "Set editor font family and optional point size: `(ed 'set-font! \"DejaVu Sans Mono\" [12])`."
    (apply qt-code-editor-set-font! handle family rest) self)
  (method (font-family) "Return current font family name." (qt-code-editor-font-family handle))
  (method (font-size) "Return current font size in points." (qt-code-editor-font-size handle))
  (method (set-colors! gutter-bg gutter-border gutter-fg gutter-active-fg cur-line-bg paren-bg paren-fg)
    "Customize gutter, current-line, and matching-paren colors live."
    (qt-code-editor-set-colors! handle gutter-bg gutter-border gutter-fg gutter-active-fg cur-line-bg paren-bg paren-fg)
    self)
  (method (set-syntax-colors! kw builtin type num sym colon str cmt)
    "Customize Lisp syntax highlighter palette live and rehighlight immediately."
    (qt-code-editor-set-syntax-colors! handle kw builtin type num sym colon str cmt)
    self)
  (method (set-wrap! b) "Enable or disable soft word wrap." (qt-code-editor-set-wrap! handle b) self)
  (method (cursor-pos) "Return 0-based character offset of cursor." (qt-code-editor-cursor-pos handle))
  (method (set-cursor-pos! pos . rest)
    "Move cursor to character offset `pos`; optional `[keep-anchor?=#f]` to extend selection."
    (apply qt-code-editor-set-cursor-pos! handle pos rest) self)
  (method (cursor-line) "Return 1-based cursor line number." (qt-code-editor-cursor-line handle))
  (method (cursor-col) "Return 1-based cursor column number." (qt-code-editor-cursor-col handle))
  (method (selection-start) "Return start offset of current selection." (qt-code-editor-selection-start handle))
  (method (selection-end) "Return end offset of current selection." (qt-code-editor-selection-end handle))
  (method (selected-text) "Return currently selected text." (qt-code-editor-selected-text handle))
  (method (set-selection! a b) "Select text range `[a, b)`." (qt-code-editor-set-selection! handle a b) self)
  (method (insert! s) "Insert text at current cursor position." (qt-code-editor-insert! handle s) self)
  (method (replace-range! a b s) "Replace text range `[a, b)` with string `s`." (qt-code-editor-replace-range! handle a b s) self)
  (method (scroll-to-bottom!) "Scroll viewport to bottom." (qt-code-editor-scroll-bottom! handle) self)
  (method (undo!) (qt-code-editor-action! handle "undo") self)
  (method (redo!) (qt-code-editor-action! handle "redo") self)
  (method (copy!) (qt-code-editor-action! handle "copy") self)
  (method (cut!)  (qt-code-editor-action! handle "cut") self)
  (method (paste!) (qt-code-editor-action! handle "paste") self)
  (method (select-all!) (qt-code-editor-action! handle "select-all") self)
  (method (on-key-press cb)
    "Intercept keypresses: `(lambda (key text ctrl? alt? shift?) -> consumed?)`."
    (qt-code-editor-on-key-press! handle cb) self)
  (method (on-cursor-change cb)
    "Register `(lambda (pos line col) ...)` callback on cursor movement."
    (qt-code-editor-on-cursor-change! handle cb) self)
  (method (on-change cb)
    "Register 0-arg callback invoked when buffer text changes."
    (qt-code-editor-on-change! handle cb) self))

(define-class CheckBox (Widget)
  "Boolean toggle checkbox with label."
  (constructor args
    "Create a CheckBox with optional caption."
    (setq handle (apply qt-checkbox-new args)))
  (method (checked?) "Return #t if checked." (qt-checkbox-checked? handle))
  (method (set-checked! b) "Set checked state (#t or #f)." (qt-checkbox-set-checked! handle b) self)
  (method (on-toggle cb) "Register (lambda (checked?) ...) callback." (qt-checkbox-on-toggle! handle cb) self))

(define-class Slider (Widget)
  "Integer range slider widget."
  (constructor args
    "Create a Slider via (Slider lo hi [val]) or (Slider 'vertical)."
    (if (and (>= (length args) 2) (number? (car args)))
        (begin
          (setq handle (qt-slider-new 'horizontal))
          (qt-slider-set-range! handle (car args) (cadr args))
          (when (>= (length args) 3)
            (qt-slider-set-value! handle (caddr args))))
        (setq handle (apply qt-slider-new args))))
  (method (set-range! lo hi) "Set minimum and maximum integer values." (qt-slider-set-range! handle lo hi) self)
  (method (value) "Return current slider integer value." (qt-slider-value handle))
  (method (set-value! v) "Set current slider value." (qt-slider-set-value! handle v) self)
  (method (on-change cb) "Register (lambda (val) ...) callback." (qt-slider-on-change! handle cb) self))

(define-class SpinBox (Widget)
  "Floating-point numeric spinbox input."
  (constructor args
    "Create a SpinBox with optional (lo hi [val])."
    (setq handle (qt-spinbox-new))
    (when (>= (length args) 2)
      (qt-spinbox-set-range! handle (car args) (cadr args)))
    (when (>= (length args) 3)
      (qt-spinbox-set-value! handle (caddr args))))
  (method (set-range! lo hi) "Set numeric range [lo, hi]." (qt-spinbox-set-range! handle lo hi) self)
  (method (set-step! s) "Set single-step increment." (qt-spinbox-set-step! handle s) self)
  (method (set-decimals! n) "Set number of displayed decimal places." (qt-spinbox-set-decimals! handle n) self)
  (method (value) "Return current float value." (qt-spinbox-value handle))
  (method (set-value! v) "Set current value." (qt-spinbox-set-value! handle v) self)
  (method (on-change cb) "Register (lambda (val) ...) callback." (qt-spinbox-on-change! handle cb) self))

(define-class ProgressBar (Widget)
  "Progress bar indicator widget."
  (constructor args
    "Create a ProgressBar with optional (lo hi)."
    (setq handle (qt-progress-new))
    (when (>= (length args) 2)
      (qt-progress-set-range! handle (car args) (cadr args))))
  (method (set-range! lo hi) "Set min/max range." (qt-progress-set-range! handle lo hi) self)
  (method (value) "Return current progress integer." (qt-progress-value handle))
  (method (set-value! v) "Set current progress integer." (qt-progress-set-value! handle v) self))

(define-class ComboBox (Widget)
  "Drop-down selection list widget."
  (constructor items
    "Create a ComboBox populated with optional initial items."
    (setq handle (qt-combo-new))
    (for-each (lambda (it) (qt-combo-add-item! handle it)) items))
  (method (add-item! s) "Append one item string." (qt-combo-add-item! handle s) self)
  (method (add-items! lst)
    "Append a list of item strings."
    (for-each (lambda (it) (qt-combo-add-item! handle it)) lst)
    self)
  (method (current-index) "Return selected 0-based index." (qt-combo-current-index handle))
  (method (current-text) "Return selected item text." (qt-combo-current-text handle))
  (method (set-current-index! i) "Select item by index." (qt-combo-set-current-index! handle i) self)
  (method (on-change cb) "Register (lambda (idx text) ...) callback." (qt-combo-on-change! handle cb) self))

;; ==================== Offscreen Image / Sprite ====================

(define-class Image ()
  "Offscreen RGBA8888 image / sprite loaded from a file, PyTorch Tensor, or created procedurally."
  (fields handle)
  (constructor args
    "Create an Image / Sprite:
  (Image \"path.png\")           ; load PNG/JPG/BMP/GIF/WebP with alpha
  (Image tensor [auto-scale?])  ; create from PyTorch Tensor ([H,W], [H,W,3/4], or [1/3/4,H,W])
  (Image width height [color])  ; blank offscreen RGBA image (default transparent)
  (Image 'from-handle raw-ptr)  ; wrap an existing QImage pointer handle"
    (cond
      ((and (= (length args) 2) (eq? (car args) 'from-handle))
       (setq handle (cadr args)))
      ((and (>= (length args) 1) (string? (car args)))
       (setq handle (qt-image-load (car args))))
      ((and (>= (length args) 1) (tensor? (car args)))
       (setq handle (apply qt-image-from-tensor args)))
      ((>= (length args) 2)
       (setq handle (apply qt-image-new args)))
      (else
       (error "Image: expects (Image \"path\"), (Image tensor [auto-scale?]), or (Image w h [color])"))))

  (method (width)  "Return image width in pixels."  (qt-image-width handle))
  (method (height) "Return image height in pixels." (qt-image-height handle))
  (method (size)   "Return (width height) in pixels." (list (qt-image-width handle) (qt-image-height handle)))
  (method (save! path) "Save image to PNG/JPG/etc. file path." (qt-image-save! handle path))
  (method (->tensor) "Convert RGBA image to [H, W, 4] uint8 PyTorch Tensor." (qt-image->tensor handle))

  ;; Non-mutating transforms returning a new Image
  (method (crop x y w h)
    "Return a new cropped Image from sub-rectangle (x, y, w, h)."
    (Image 'from-handle (qt-image-crop handle x y w h)))
  (method (scale w h . rest)
    "Return a new Image scaled to (w, h); optional [smooth?] (default #t; #f for crisp pixel art)."
    (Image 'from-handle (apply qt-image-scale handle w h rest)))
  (method (flip . rest)
    "Return a new flipped Image: (img 'flip [horiz?] [vert?]) (default #t #f)."
    (Image 'from-handle (apply qt-image-flip handle rest)))
  (method (rotate angle-deg . rest)
    "Return a new Image rotated by angle-deg degrees; optional [smooth?] (default #t)."
    (Image 'from-handle (apply qt-image-rotate handle angle-deg rest)))

  ;; Procedural drawing directly onto this offscreen sprite
  (method (clear . rest) "Fill image with color (default transparent)." (apply qt-image-clear! handle rest) self)
  (method (draw-line x1 y1 x2 y2 . rest) "Draw line on image." (apply qt-image-draw-line! handle x1 y1 x2 y2 rest) self)
  (method (draw-rect x y w h . rest) "Draw rectangle on image." (apply qt-image-draw-rect! handle x y w h rest) self)
  (method (draw-circle cx cy r . rest) "Draw circle on image." (apply qt-image-draw-circle! handle cx cy r rest) self)
  (method (draw-polygon pts . rest) "Draw polygon on image." (apply qt-image-draw-polygon! handle pts rest) self)
  (method (draw-text x y txt . rest) "Draw text on image." (apply qt-image-draw-text! handle x y txt rest) self)
  (method (draw-image img x y . rest)
    "Composite another Image/Sprite onto this image at (x, y) with optional [w h angle-deg opacity smooth?]."
    (let ((ih (if (is-a? img Image) (field img 'handle) img)))
      (apply qt-image-draw-image! handle ih x y rest))
    self))

(define Sprite Image
  "Alias for `Image`: offscreen RGBA8888 sprite loaded from file, Tensor, or drawn procedurally.")

;; ==================== Canvas & PyTorch Tensor Viewer ====================

(define-class Canvas (Widget)
  "2D vector drawing surface and direct PyTorch Tensor image viewer with mouse/keyboard events."
  (fields (buf-w 320) (buf-h 240))
  (constructor args
    "Create a Canvas with optional backing resolution (width height), default 320x240."
    (let ((w (if (>= (length args) 1) (car args) 320))
          (h (if (>= (length args) 2) (cadr args) 240)))
      (setq buf-w w buf-h h handle (qt-canvas-new w h))))
  (method (clear . args) "Fill canvas with color (default dark slate)." (apply qt-canvas-clear! handle args) self)
  (method (draw-line x1 y1 x2 y2 . rest)
    "Draw line segment from (x1,y1) to (x2,y2) with optional [color line-width]."
    (apply qt-canvas-draw-line! handle x1 y1 x2 y2 rest) self)
  (method (draw-rect x y w h . rest)
    "Draw rectangle at (x,y,w,h) with optional [fill-color stroke-color line-width]."
    (apply qt-canvas-draw-rect! handle x y w h rest) self)
  (method (draw-circle cx cy r . rest)
    "Draw circle at (cx,cy) with radius r and optional [fill-color stroke-color line-width]."
    (apply qt-canvas-draw-circle! handle cx cy r rest) self)
  (method (draw-text x y txt . rest)
    "Draw text at (x,y) with optional [color point-size]."
    (apply qt-canvas-draw-text! handle x y txt rest) self)
  (method (draw-polyline pts . rest)
    "Draw connected line segments through '((x y) ...) with optional [color line-width]."
    (apply qt-canvas-draw-polyline! handle pts rest) self)
  (method (draw-polygon pts . rest)
    "Draw filled/stroked polygon through '((x y) ...) with optional [fill stroke line-width]."
    (apply qt-canvas-draw-polygon! handle pts rest) self)
  (method (set-tensor! t . rest)
    "Render a PyTorch Tensor ([H,W], [H,W,3], or [3,H,W]) onto the canvas; optional [auto-scale?]."
    (apply qt-canvas-set-tensor! handle t rest) self)
  (method (draw-image img x y . rest)
    "Paint an Image/Sprite at (x, y) with alpha blending and optional [w h angle-deg opacity smooth?]."
    (let ((ih (if (is-a? img Image) (field img 'handle) img)))
      (apply qt-canvas-draw-image! handle ih x y rest))
    self)
  (method (draw-sprite sheet sx sy sw sh dx dy . rest)
    "Blit sub-rectangle (sx, sy, sw, sh) from a sprite sheet Image onto (dx, dy) with optional [dw dh angle-deg opacity smooth?]."
    (let ((sh-h (if (is-a? sheet Image) (field sheet 'handle) sheet)))
      (apply qt-canvas-draw-sprite! handle sh-h sx sy sw sh dx dy rest))
    self)
  (method (draw-tensor t x y . rest)
    "Composite a PyTorch Tensor ([H,W], [H,W,3/4], or [1/3/4,H,W]) onto (x, y) with optional [w h auto-scale? angle-deg opacity smooth?]."
    (apply qt-canvas-draw-tensor! handle t x y rest) self)
  (method (->image)
    "Return a snapshot copy of the canvas backing buffer as an Image."
    (Image 'from-handle (qt-canvas->image handle)))
  (method (save! path) "Save canvas image to PNG/image file path." (qt-canvas-save! handle path))
  (method (set-keep-aspect! keep?)
    "Preserve backing buffer aspect ratio (letterboxed) when widget is resized."
    (qt-canvas-set-keep-aspect! handle keep?) self)
  (method (on-mouse-press cb) "Register (lambda (x y button) ...) mouse press handler." (qt-canvas-on-mouse-press! handle cb) self)
  (method (on-mouse-move cb) "Register (lambda (x y buttons) ...) mouse move handler." (qt-canvas-on-mouse-move! handle cb) self)
  (method (on-mouse-release cb) "Register (lambda (x y button) ...) mouse release handler." (qt-canvas-on-mouse-release! handle cb) self)
  (method (on-wheel cb) "Register (lambda (x y delta-y delta-x) ...) mouse wheel handler." (qt-canvas-on-wheel! handle cb) self)
  (method (on-key-press cb) "Register (lambda (key-sym) ...) keyboard press handler." (qt-canvas-on-key-press! handle cb) self)
  (method (on-key-release cb) "Register (lambda (key-sym) ...) keyboard release handler." (qt-canvas-on-key-release! handle cb) self))

;; Subclass of Canvas specialized for live 2D line plots (e.g. training loss curves)
(define-class PlotCanvas (Canvas)
  "Canvas subclass for auto-scaled 2D line plots (e.g. live loss curves or waveforms)."
  (fields (bg "#181824") (grid-color "#303048"))
  (constructor args
    "Create a PlotCanvas with optional (width height)."
    (apply super 'init args))
  (method (plot! ys . rest)
    "Plot numeric list ys with optional [color title]."
    (let* ((color (if (>= (length rest) 1) (car rest) "#66e0ff"))
           (title (if (>= (length rest) 2) (cadr rest) ""))
           (n (length ys)))
      (self 'clear bg)
      (let ((pad-l 45) (pad-r 15) (pad-t 28) (pad-b 24))
        (let ((pw (- buf-w pad-l pad-r))
              (ph (- buf-h pad-t pad-b)))
          (self 'draw-rect pad-l pad-t pw ph #f grid-color 1.0)
          (when (> (string-length title) 0)
            (self 'draw-text pad-l 18 title "#e0e0f0" 11))
          (when (>= n 2)
            (let* ((ymin (apply min ys))
                   (ymax (apply max ys))
                   (span (if (= ymax ymin) 1.0 (- ymax ymin)))
                   (pts (let loop ((i 0) (rest-y ys) (acc '()))
                          (if (null? rest-y)
                              (reverse acc)
                              (let ((px (+ pad-l (* (/ i (- n 1.0)) pw)))
                                    (py (+ pad-t (- ph (* (/ (- (car rest-y) ymin) span) ph)))))
                                (loop (+ i 1) (cdr rest-y) (cons (list px py) acc)))))))
              (self 'draw-polyline pts color 2.0)
              (let ((fmt (lambda (v) (/ (round (* v 1000.0)) 1000.0))))
                (self 'draw-text 4 (+ pad-t 10) (format "~a" (fmt ymax)) "#9090b0" 8)
                (self 'draw-text 4 (+ pad-t ph) (format "~a" (fmt ymin)) "#9090b0" 8)))))))
    self))

;; ==================== Timer ====================

(define-class Timer ()
  "Periodic or one-shot Qt timer firing a Scheme closure."
  (fields handle)
  (constructor ()
    "Create a stopped Timer."
    (setq handle (qt-timer-new)))
  (method (start! ms) "Start timer firing every ms milliseconds." (qt-timer-start! handle ms) self)
  (method (stop!) "Stop timer." (qt-timer-stop! handle) self)
  (method (active?) "Return #t if timer is currently running." (qt-timer-active? handle))
  (method (set-single-shot! b) "Set one-shot mode (#t) vs repeating (#f)." (qt-timer-set-single-shot! handle b) self)
  (method (on-timeout cb) "Register 0-arg (lambda () ...) callback fired on each tick." (qt-timer-on-timeout! handle cb) self))
