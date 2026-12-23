;; Automated test suite for the LiTorch Qt 6 IDE (Emacs mode, Standard mode, REPL, File I/O)
;; Run headless: QT_QPA_PLATFORM=offscreen ./litorch tests/test_ide.scm

(import "ide")

(define *passed* 0)
(define *failed* 0)

(define (check name cond)
  (if cond
      (setq *passed* (+ *passed* 1))
      (begin
        (setq *failed* (+ *failed* 1))
        (println (format "  FAIL: ~a" name)))))

(define (str-contains? hay needle)
  (>= (%ide-str-find hay needle 0) 0))

;; Helper to simulate a keypress directly through LiTorchIDE's key dispatcher
(define (send-key ide ed key text ctrl? alt? shift? is-repl?)
  (ide '%handle-editor-key ed key text ctrl? alt? shift? is-repl?))

(println "=== Testing LiTorch IDE ===")

;; ------------------------------------------------------------------
;; 1. S-expression & Lisp indentation utilities
;; ------------------------------------------------------------------
(check "parens balanced simple"     (%ide-parens-balanced? "(define x (+ 1 2))"))
(check "parens unbalanced open"     (not (%ide-parens-balanced? "(define x (+ 1 2)")))
(check "parens ignore string"       (%ide-parens-balanced? "(println \")(\")"))
(check "parens ignore comment"      (%ide-parens-balanced? "(+ 1 2) ; ((("))
(check "parens square brackets"     (%ide-parens-balanced? "(t [0:3, :])"))
(check "parens mismatched bracket"  (not (%ide-parens-balanced? "(t [0:3)")))

(let ((code "(define (sq x)\n  (* x x))\n(sq 7)"))
  (check "sexp-before closing paren"
         (string=? (%ide-sexp-before code (string-length code)) "(sq 7)"))
  (check "sexp-before defun end"
         (string=? (%ide-sexp-before code 25) "(define (sq x)\n  (* x x))"))
  (check "top-form-at inside defun"
         (string=? (%ide-top-form-at code 10) "(define (sq x)\n  (* x x))"))
  (check "top-form-at second form"
         (string=? (%ide-top-form-at code 28) "(sq 7)"))
  (check "indent inside define"
         (= (%ide-compute-indent "(define (foo x)\n" 16) 2))
  (check "indent nested depth 2"
         (= (%ide-compute-indent "(define (foo x)\n  (+ x\n" 23) 4)))

;; ------------------------------------------------------------------
;; 2. Launch IDE (headless offscreen Qt)
;; ------------------------------------------------------------------
(define ide (LiTorchIDE 'mode 'emacs 'load-prefs? #f))
(define ed  (field ide 'editor))
(define ro  (field ide 'repl-out))
(define ri  (field ide 'repl-in))
(define app (Application))

(check "initial mode is emacs" (eq? (field ide 'mode) 'emacs))
(check "welcome buffer loaded" (str-contains? (ed.text) "Welcome to the LiTorch IDE"))
(check "REPL banner present"   (str-contains? (ro.text) "LiTorch IDE Interactive REPL"))

;; ------------------------------------------------------------------
;; 3. Emacs Mode Navigation, Mark, Kill-Ring, Yank, Transpose, Undo
;; ------------------------------------------------------------------
(ed.set-text! "alpha beta\ngamma delta\nepsilon zeta")
(ed.set-cursor-pos! 0)

;; C-f, C-e, C-a, C-n, C-p, M-f, M-b, M->, M-<
(check "Emacs C-f consumed" (send-key ide ed 70 "" #t #f #f #f))
(check "Emacs C-f moved to 1" (= (ed.cursor-pos) 1))

(send-key ide ed 69 "" #t #f #f #f) ; C-e
(check "Emacs C-e end of line 1" (= (ed.cursor-pos) 10))

(send-key ide ed 65 "" #t #f #f #f) ; C-a
(check "Emacs C-a start of line 1" (= (ed.cursor-pos) 0))

(send-key ide ed 78 "" #t #f #f #f) ; C-n
(check "Emacs C-n moved to line 2" (= (ed.cursor-line) 2))

(send-key ide ed 80 "" #t #f #f #f) ; C-p
(check "Emacs C-p moved back to line 1" (= (ed.cursor-line) 1))

(send-key ide ed 70 "" #f #t #f #f) ; M-f
(check "Emacs M-f word forward" (= (ed.cursor-pos) 5))

(send-key ide ed 66 "" #f #t #f #f) ; M-b
(check "Emacs M-b word backward" (= (ed.cursor-pos) 0))

(send-key ide ed 62 "" #f #t #t #f) ; M->
(check "Emacs M-> end of buffer" (= (ed.cursor-pos) (string-length (ed.text))))

(send-key ide ed 60 "" #f #t #t #f) ; M-<
(check "Emacs M-< start of buffer" (= (ed.cursor-pos) 0))

;; C-SPC (set mark) + M-f + C-w (kill region) + C-e + C-y (yank)
(send-key ide ed *IDE-K-SPACE* " " #t #f #f #f) ; C-SPC
(check "Emacs C-SPC sets mark" (= (field ide 'mark-pos) 0))
(send-key ide ed 70 "" #f #t #f #f) ; M-f -> selects "alpha"
(check "Emacs active mark selects region" (string=? (ed.selected-text) "alpha"))
(send-key ide ed 87 "" #t #f #f #f) ; C-w kill region
(check "Emacs C-w saved to kill-ring" (string=? (field ide 'kill-ring) "alpha"))
(check "Emacs C-w deleted region" (string=? (substring (ed.text) 0 5) " beta"))

(send-key ide ed 69 "" #t #f #f #f) ; C-e
(send-key ide ed 89 "" #t #f #f #f) ; C-y yank
(check "Emacs C-y yanked text" (str-contains? (ed.text) " betaalpha"))

;; C-k (kill to end of line) + C-y
(ed.set-text! "hello world\nsecond line")
(ed.set-cursor-pos! 6)
(send-key ide ed 75 "" #t #f #f #f) ; C-k
(check "Emacs C-k killed 'world'" (string=? (field ide 'kill-ring) "world"))
(check "Emacs C-k text updated" (string=? (ed.text) "hello \nsecond line"))

;; C-d (delete forward char) & C-t (transpose)
(ed.set-text! "abcd")
(ed.set-cursor-pos! 1)
(send-key ide ed 68 "" #t #f #f #f) ; C-d deletes 'b'
(check "Emacs C-d deleted char" (string=? (ed.text) "acd"))
(ed.set-cursor-pos! 1)
(send-key ide ed 84 "" #t #f #f #f) ; C-t swaps 'a' and 'c'
(check "Emacs C-t transposed chars" (string=? (ed.text) "cad"))

;; C-M-f / C-M-b (S-expr navigation)
(ed.set-text! "(+ 1 2) (* 3 4)")
(ed.set-cursor-pos! 0)
(send-key ide ed 70 "" #t #t #f #f) ; C-M-f
(check "Emacs C-M-f jumped past first sexp" (= (ed.cursor-pos) 7))
(send-key ide ed 66 "" #t #t #f #f) ; C-M-b
(check "Emacs C-M-b jumped back to start" (= (ed.cursor-pos) 0))

;; C-g cancels mark & chord
(send-key ide ed 88 "" #t #f #f #f) ; C-x prefix
(check "Emacs C-x enters chord" (eq? (field ide 'chord) 'cx))
(send-key ide ed 71 "" #t #f #f #f) ; C-g quit
(check "Emacs C-g cancels chord" (not (field ide 'chord)))

;; C-x C-e (eval sexp before cursor), C-c C-c (eval top-level form), C-c C-l (eval buffer)
(ed.set-text! "(define *ide-test-var* 41)\n(define (ide-inc n)\n  (+ n 1))\n(ide-inc *ide-test-var*)")
;; C-c C-l runs entire buffer
(send-key ide ed 67 "" #t #f #f #f) ; C-c
(send-key ide ed 76 "" #t #f #f #f) ; C-l
(check "Emacs C-c C-l evaluated buffer" (try (= *ide-test-var* 41) (catch _ #f)))
(check "Emacs C-c C-l showed result 42 in REPL" (str-contains? (ro.text) "=> 42"))

;; C-x C-e evaluates single sexp before cursor
(ed.set-text! "(+ 100 23)")
(ed.set-cursor-pos! 10)
(send-key ide ed 88 "" #t #f #f #f) ; C-x
(send-key ide ed 69 "" #t #f #f #f) ; C-e
(check "Emacs C-x C-e evaluated sexp" (str-contains? (ro.text) "=> 123"))

;; C-c C-c evaluates enclosing top-level form
(ed.set-text! "(define *ide-top-form-ok* 999)\n(define *ide-other* 111)")
(ed.set-cursor-pos! 12) ; inside first form
(send-key ide ed 67 "" #t #f #f #f) ; C-c
(send-key ide ed 67 "" #t #f #f #f) ; C-c
(check "Emacs C-c C-c evaluated top form" (try (= *ide-top-form-ok* 999) (catch _ #f)))

;; C-x h selects entire buffer
(send-key ide ed 88 "" #t #f #f #f) ; C-x
(send-key ide ed 72 "" #f #f #f #f) ; h
(check "Emacs C-x h selected whole buffer" (= (string-length (ed.selected-text)) (string-length (ed.text))))

;; Tab Lisp indentation
(ed.set-text! "(define (f x)\n(+ x 1))")
(ed.set-cursor-pos! 14) ; start of second line
(send-key ide ed *IDE-K-TAB* "\t" #f #f #f #f)
(check "Tab indented line inside define by 2 spaces"
       (string=? (ed.text) "(define (f x)\n  (+ x 1))"))

;; ------------------------------------------------------------------
;; 4. Standard / Regular Mode & Mode Switching
;; ------------------------------------------------------------------
(send-key ide ed 69 "" #f #t #f #f) ; Alt+E switches Emacs -> Standard
(check "Alt+E switched to standard mode" (eq? (field ide 'mode) 'standard))

;; Standard mode lets Qt handle normal Ctrl+C, Ctrl+V, Ctrl+A, typing
(check "Standard mode passes Ctrl+C to Qt" (not (send-key ide ed 67 "" #t #f #f #f)))
(check "Standard mode passes Ctrl+V to Qt" (not (send-key ide ed 86 "" #t #f #f #f)))
(check "Standard mode passes Ctrl+A to Qt" (not (send-key ide ed 65 "" #t #f #f #f)))

;; Standard mode Shift+Enter evaluates S-expr or selection
(ed.set-text! "(* 6 7)")
(ed.set-cursor-pos! 7)
(check "Standard Shift+Enter consumed" (send-key ide ed *IDE-K-RET* "\n" #f #f #t #f))
(check "Standard Shift+Enter evaluated (* 6 7)" (str-contains? (ro.text) "=> 42"))

;; Standard mode F5 runs entire buffer
(ed.set-text! "(define *ide-f5-ok* 777)\n*ide-f5-ok*")
(check "Standard F5 consumed" (send-key ide ed *IDE-K-F5* "" #f #f #f #f))
(check "Standard F5 ran buffer" (try (= *ide-f5-ok* 777) (catch _ #f)))

;; Switch back via REPL meta-command :emacs
(ide.eval-code! ":emacs" "REPL")
(check "REPL :emacs switched mode back" (eq? (field ide 'mode) 'emacs))
(ide.eval-code! ":standard" "REPL")
(check "REPL :standard switched mode" (eq? (field ide 'mode) 'standard))
(ide.set-mode! 'emacs)

;; ------------------------------------------------------------------
;; 5. Interactive REPL: Stdout Capture, Errors, Meta-commands, History
;; ------------------------------------------------------------------
(ide.eval-code! "(begin (println \"HELLO-FROM-IDE-REPL\") (+ 10 20 30))" "REPL")
(check "REPL captured stdout println" (str-contains? (ro.text) "HELLO-FROM-IDE-REPL"))
(check "REPL printed return value 60" (str-contains? (ro.text) "=> 60"))

;; Error handling must not crash the IDE
(define err-res (ide.eval-code! "(/ 1 0)" "REPL"))
(check "REPL caught division-by-zero cleanly" (not err-res))
(check "REPL displayed error message" (str-contains? (ro.text) "Error"))

;; Meta-commands :p, :gc, :help
(ide.eval-code! ":p (tensor '(1 2 3))" "REPL")
(check "REPL :p pretty-printed tensor" (str-contains? (ro.text) "1"))
(ide.eval-code! ":gc" "REPL")
(ide.eval-code! ":help" "REPL")
(check "REPL :help printed quick ref" (str-contains? (ro.text) "Quick Reference"))

;; REPL input multi-line & history
(ri.set-text! "(+ 5 6)")
(send-key ide ri *IDE-K-RET* "\n" #f #f #f #t) ; Enter on balanced expr submits
(check "REPL balanced Enter evaluated (+ 5 6)" (str-contains? (ro.text) "=> 11"))
(check "REPL input cleared after submit" (string=? (ri.text) ""))

;; Unbalanced Enter inserts indented newline instead of submitting
(ri.set-text! "(define (g x)")
(ri.set-cursor-pos! 13)
(send-key ide ri *IDE-K-RET* "\n" #f #f #f #t)
(check "REPL unbalanced Enter inserted newline + indent"
       (string=? (ri.text) "(define (g x)\n  "))

;; M-p recalls previous REPL entry
(send-key ide ri 80 "" #f #t #f #t) ; M-p
(check "REPL M-p recalled history" (string=? (ri.text) "(+ 5 6)"))

;; ------------------------------------------------------------------
;; 6. File Save / Open Round-trip, Find, & Screenshot
;; ------------------------------------------------------------------
(define tmp-file "/tmp/litorch_ide_test_buf.scm")
(ed.set-text! ";; Saved by test_ide.scm\n(define ide-saved-val 31415)\n")
(check "save-file! succeeded" (ide.save-file! tmp-file))
(check "modified? cleared after save" (not (field ide 'modified?)))

(ide.new-file!)
(check "new-file! reset buffer" (str-contains? (ed.text) "New LiTorch script"))

(check "open-file! succeeded" (ide.open-file! tmp-file))
(check "open-file! restored text" (str-contains? (ed.text) "31415"))

(ed.set-cursor-pos! 0)
(ide.find-next! "31415")
(check "find-next! selected match" (string=? (ed.selected-text) "31415"))

;; ------------------------------------------------------------------
;; 7. Toolbar Font Controls, Preferences Panel, Themes & Persistence
;; ------------------------------------------------------------------
(define btn-inc (field ide 'btn-font-inc))
(define btn-dec (field ide 'btn-font-dec))
(define lbl-fsz (field ide 'lbl-font-size))

(check "initial font size is 11pt" (= (field ide 'font-size) 11))
(check "toolbar font label shows 11pt" (string=? (lbl-fsz.text) "11pt"))

;; Click toolbar A+ and A- buttons
(btn-inc.click!)
(check "toolbar A+ increased font size to 12" (= (field ide 'font-size) 12))
(check "editor font-size updated to 12" (= (ed.font-size) 12))
(check "REPL output font-size updated to 12" (= (ro.font-size) 12))
(check "toolbar font label updated to 12pt" (string=? (lbl-fsz.text) "12pt"))

(btn-dec.click!)
(btn-dec.click!)
(check "toolbar A- decreased font size to 10" (= (field ide 'font-size) 10))
(check "toolbar font label updated to 10pt" (string=? (lbl-fsz.text) "10pt"))

;; Keyboard shortcuts Ctrl+= and Ctrl+-
(send-key ide ed 61 "" #t #f #f #f) ; Ctrl+=
(check "Ctrl+= increased font size to 11" (= (field ide 'font-size) 11))
(send-key ide ed 45 "" #t #f #f #f) ; Ctrl+-
(check "Ctrl+- decreased font size to 10" (= (field ide 'font-size) 10))

;; Open Preferences panel & customize font, theme, and individual colors
(ide.open-preferences!)
(check "preferences window created" (not (not (field ide 'prefs-win))))
(define fonts (field ide 'font-list))
(check "monospace fonts discovered" (and (pair? fonts) (string=? (car fonts) "Monospace")))
(let ((alt-font (if (pair? (cdr fonts)) (cadr fonts) "Monospace")))
  (ide.set-font! alt-font 14)
  (check "set-font! updated font-family" (string=? (field ide 'font-family) alt-font))
  (check "set-font! updated font-size to 14" (= (ed.font-size) 14)))

;; Theme preset switching (including via REPL :theme command)
(check "set-theme! Dracula succeeded" (ide.set-theme! "Dracula"))
(check "theme-name is Dracula" (string=? (field ide 'theme-name) "Dracula"))
(check "Dracula ed-bg applied" (string=? (dict-ref (field ide 'colors) 'ed-bg) "#282a36"))

(ide.eval-code! ":theme Solarized Dark" "REPL")
(check "REPL :theme switched to Solarized Dark" (string=? (field ide 'theme-name) "Solarized Dark"))
(check "Solarized ed-bg applied" (string=? (dict-ref (field ide 'colors) 'ed-bg) "#002b36"))

;; Individual color customization marks theme as Custom
(check "set-color! valid hex accepted" (ide.set-color! 'syn-kw "#ff00aa"))
(check "set-color! invalid hex rejected" (not (ide.set-color! 'syn-kw "not-a-hex")))
(check "custom color stored" (string=? (dict-ref (field ide 'colors) 'syn-kw) "#ff00aa"))
(check "theme switched to Custom" (string=? (field ide 'theme-name) "Custom"))

;; Preferences save / reset / load round-trip
(define tmp-prefs "/tmp/litorch_ide_test_prefs.scm")
(check "save-preferences! succeeded" (ide.save-preferences! tmp-prefs))
(check "saved prefs file exists" (file-exists? tmp-prefs))

(ide.reset-preferences!)
(check "reset-preferences! restored One Dark" (string=? (field ide 'theme-name) "One Dark"))
(check "reset-preferences! restored 11pt" (= (field ide 'font-size) 11))

(check "load-preferences! succeeded" (ide.load-preferences! tmp-prefs))
(check "loaded prefs restored font size 14" (= (field ide 'font-size) 14))
(check "loaded prefs restored custom syn-kw" (string=? (dict-ref (field ide 'colors) 'syn-kw) "#ff00aa"))

;; ------------------------------------------------------------------
;; 8. Optional Multi-Language / NL -> LiTorch Translator Window
;; ------------------------------------------------------------------
(check "looks-like-python detects PyTorch class"
       (%ide-looks-like-python? "import torch\nclass Net(nn.Module):\n    def forward(self, x):\n        return x\n"))
(check "looks-like-python rejects C++"
       (not (%ide-looks-like-python? "#include <vector>\ndouble dot(std::vector<double> a) { return 0; }")))
(check "looks-like-python rejects plain English"
       (not (%ide-looks-like-python? "Write a ResNet block with two 3x3 convolutions and a skip connection.")))

;; Open Translator via toolbar button & REPL meta-command
(define btn-tr (field ide 'btn-translate))
(btn-tr.click!)
(check "translator window created" (not (not (field ide 'tr-win))))

;; Real PyTorch (Python) -> LiTorch AST translation via Auto-Detect
(define py-snippet
"import torch
import torch.nn as nn

class TinyTranslatorMLP(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.fc1 = nn.Linear(d_in, 8)
        self.fc2 = nn.Linear(8, d_out)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))
")
(define tr-scm (ide.translate-source! py-snippet "Auto-Detect"))
(check "PyTorch Auto-Detect translation succeeded" (string? tr-scm))
(check "PyTorch translation emitted define-class TinyTranslatorMLP"
       (str-contains? tr-scm "(define-class TinyTranslatorMLP (Module)"))
(check "PyTorch translation emitted Linear & nn-relu"
       (and (str-contains? tr-scm "(Linear d_in 8)")
            (str-contains? tr-scm "(nn-relu")))

;; Insert at exact cursor position inside main editor (preserving surrounding code)
(ed.set-text! ";; BEFORE\n\n;; AFTER\n")
(ed.set-cursor-pos! 10) ; right on the blank line between BEFORE and AFTER
(check "insert-translation! succeeded" (ide.insert-translation!))
(let ((buf (ed.text)))
  (check "inserted code preserves prefix ;; BEFORE"
         (string=? (substring buf 0 10) ";; BEFORE\n"))
  (check "inserted code contains translated class"
         (str-contains? buf "(define-class TinyTranslatorMLP (Module)"))
  (check "inserted code preserves suffix ;; AFTER"
         (str-contains? buf "\n;; AFTER\n")))

;; Evaluate the inserted translated PyTorch class in LiTorch and run a real forward pass!
(ide.eval-buffer!)
(ide.eval-code! "(let* ((m (TinyTranslatorMLP 4 2)) (y (m (tensor-randn '(3 4))))) (y 'shape))" "REPL")
(check "translated PyTorch module ran forward pass with shape (3 2)"
       (str-contains? (ro.text) "=> (3 2)"))

;; Natural Language & C++ translation via LLM hook (*ide-translator-llm*)
(define *captured-prompt* "")
(setq *ide-translator-llm*
      (lambda (prompt)
        (setq *captured-prompt* prompt)
        "```scheme\n(define (nl-square-sum xs)\n  (apply + (map (lambda (v) (* v v)) xs)))\n```"))

(define nl-res (ide.translate-source! "Write a function nl-square-sum that returns the sum of squares of a list xs."
                                      "Natural Language (LLM / DWIM)"))
(check "Natural Language translation stripped markdown fences"
       (string=? nl-res "(define (nl-square-sum xs)\n  (apply + (map (lambda (v) (* v v)) xs)))"))
(check "LLM prompt included LiTorch reference"
       (str-contains? *captured-prompt* "LITORCH LANGUAGE & LIBRARY REFERENCE"))

;; C++ via Auto-Detect routes to LLM and translate-and-insert! inserts at cursor in one step
(ed.set-text! ";; TOP\n\n;; END")
(ed.set-cursor-pos! 7)
(check "translate-and-insert! C++ via Auto-Detect succeeded"
       (ide.translate-and-insert! "#include <vector>\ndouble sqsum(std::vector<double> xs) { return 0; }" "Auto-Detect"))
(check "translate-and-insert! placed code between TOP and END"
       (and (str-contains? (ed.text) ";; TOP\n(define (nl-square-sum xs)")
            (str-contains? (ed.text) ";; END")))
(setq *ide-translator-llm* #f)

;; REPL :translate command & Ctrl+Shift+T shortcut
(ide.eval-code! ":translate" "REPL")
(check "REPL :translate reported open" (str-contains? (ro.text) "Opened Translator window"))
(check "Ctrl+Shift+T consumed" (send-key ide ed 84 "" #t #f #t #f))

;; ------------------------------------------------------------------
;; 9. Vim Mode (Normal, Insert, Visual, Ex Command, Operators, Counts)
;; ------------------------------------------------------------------
(define (vim-key ch . rest)
  (let* ((ctrl?  (if (and (pair? rest) (car rest)) #t #f))
         (shift? (if (and (pair? rest) (pair? (cdr rest)) (cadr rest)) #t #f))
         (k      (if (number? ch) ch 0))
         (txt    (if (string? ch) ch "")))
    (send-key ide ed k txt ctrl? #f shift? #f)))

;; Alt+E cycles: emacs -> standard -> vim -> emacs
(ide.set-mode! 'emacs)
(send-key ide ed 69 "" #f #t #f #f) ; Alt+E -> standard
(check "Alt+E cycle 1: standard" (eq? (field ide 'mode) 'standard))
(send-key ide ed 69 "" #f #t #f #f) ; Alt+E -> vim
(check "Alt+E cycle 2: vim" (eq? (field ide 'mode) 'vim))
(check "Vim starts in normal state" (eq? (field ide 'vim-state) 'normal))
(check "Vim mode-line shows VIM:NORMAL"
       (str-contains? ((field ide 'lbl-mode-line) 'text) "[VIM:NORMAL]"))
(send-key ide ed 69 "" #f #t #f #f) ; Alt+E -> emacs
(check "Alt+E cycle 3: back to emacs" (eq? (field ide 'mode) 'emacs))

;; REPL :vim command switches to Vim mode
(ide.eval-code! ":vim" "REPL")
(check "REPL :vim switched to vim mode" (eq? (field ide 'mode) 'vim))

;; Basic motions: h/j/k/l, counts (3l, 2j), w/b/e, 0/^/$, gg/G/2G, %
(ed.set-text! "  (define (add a b)\n    (+ a b))\n(add 3 4)")
(ed.set-cursor-pos! 0)

(vim-key "3")
(vim-key "l")
(check "Vim 3l moved to pos 3" (= (ed.cursor-pos) 3))

(vim-key "h")
(check "Vim h moved back to pos 2" (= (ed.cursor-pos) 2))

(vim-key "0")
(check "Vim 0 moved to line start" (= (ed.cursor-pos) 0))

(vim-key "^")
(check "Vim ^ moved to first non-ws (pos 2)" (= (ed.cursor-pos) 2))

(vim-key "%")
(check "Vim % jumped from '(' to matching ')' on line 2"
       (eq? (string-ref (ed.text) (ed.cursor-pos)) #\)))
(vim-key "%")
(check "Vim % jumped back to opening '(' at pos 2" (= (ed.cursor-pos) 2))

(vim-key "$")
(check "Vim $ moved to line 1 end" (= (ed.cursor-pos) 19))

(vim-key "2")
(vim-key "j")
(check "Vim 2j moved to line 3" (= (ed.cursor-line) 3))

(vim-key "k")
(check "Vim k moved to line 2" (= (ed.cursor-line) 2))

(vim-key "g")
(vim-key "g")
(check "Vim gg jumped to line 1 start" (= (ed.cursor-pos) 0))

(vim-key "G")
(check "Vim G jumped to end of buffer" (= (ed.cursor-pos) (string-length (ed.text))))

(vim-key "2")
(vim-key "G")
(check "Vim 2G jumped to line 2" (= (ed.cursor-line) 2))

(ed.set-text! "alpha beta gamma")
(ed.set-cursor-pos! 0)
(vim-key "w")
(check "Vim w moved to start of 'beta' (6)" (= (ed.cursor-pos) 6))
(vim-key "e")
(check "Vim e moved to end of 'beta' (9)" (= (ed.cursor-pos) 9))
(vim-key "b")
(check "Vim b moved back to start of 'beta' (6)" (= (ed.cursor-pos) 6))

;; Insert mode transitions (i, a, A, I, o, O) & Escape
(ed.set-text! "hello world")
(ed.set-cursor-pos! 0)
(vim-key "i")
(check "Vim i entered insert state" (eq? (field ide 'vim-state) 'insert))
(check "Vim insert passes regular typing to Qt (#f)" (not (send-key ide ed 65 "a" #f #f #f #f)))
(vim-key *IDE-K-ESC*)
(check "Vim Esc returned to normal state" (eq? (field ide 'vim-state) 'normal))

(vim-key "A")
(check "Vim A moved to line end and entered insert"
       (and (eq? (field ide 'vim-state) 'insert) (= (ed.cursor-pos) 11)))
(send-key ide ed 91 "" #t #f #f #f) ; Ctrl+[ -> Normal
(check "Vim Ctrl+[ returned to normal" (eq? (field ide 'vim-state) 'normal))

(ed.set-text! "(define (f x)\n  (+ x 1))")
(ed.set-cursor-pos! 0)
(vim-key "o")
(check "Vim o opened auto-indented line below in insert"
       (and (eq? (field ide 'vim-state) 'insert)
            (= (ed.cursor-line) 2)
            (= (ed.cursor-col) 3)))
(vim-key *IDE-K-ESC*)

;; Editing: x, r, dw, dd, yy, p, P, D, C, J, >>, <<, ==, u
(ed.set-text! "abcd")
(ed.set-cursor-pos! 1)
(vim-key "x")
(check "Vim x deleted 'b'" (string=? (ed.text) "acd"))
(vim-key "r")
(vim-key "Z")
(check "Vim rZ replaced 'c' with 'Z'" (string=? (ed.text) "aZd"))

(ed.set-text! "one two three")
(ed.set-cursor-pos! 0)
(vim-key "d")
(vim-key "w")
(check "Vim dw deleted 'one '" (string=? (ed.text) "two three"))
(vim-key "D")
(check "Vim D deleted to end of line" (string=? (ed.text) ""))

(ed.set-text! "line1\nline2\nline3")
(ed.set-cursor-pos! 0)
(vim-key "y")
(vim-key "y")
(vim-key "j")
(vim-key "p")
(check "Vim yy + j + p pasted line1 below line2"
       (string=? (ed.text) "line1\nline2\nline1\nline3"))

(ed.set-cursor-pos! 0)
(vim-key "2")
(vim-key "d")
(vim-key "d")
(check "Vim 2dd deleted first 2 lines" (string=? (ed.text) "line1\nline3"))

(ed.set-text! "foo\n   bar")
(ed.set-cursor-pos! 0)
(vim-key "J")
(check "Vim J joined lines with single space" (string=? (ed.text) "foo bar"))

;; Indentation: >>, <<, ==
(ed.set-text! "(define (k x)\n(+ x 1))")
(ed.set-cursor-pos! 14)
(vim-key ">")
(vim-key ">")
(check "Vim >> indented line by 2 spaces" (string=? (ed.text) "(define (k x)\n  (+ x 1))"))
(vim-key "<")
(vim-key "<")
(check "Vim << unindented line" (string=? (ed.text) "(define (k x)\n(+ x 1))"))
(vim-key "=")
(vim-key "=")
(check "Vim == smart Lisp auto-indented line" (string=? (ed.text) "(define (k x)\n  (+ x 1))"))

;; Operator + paren motion d%
(ed.set-text! "pre (+ 1 2) post")
(ed.set-cursor-pos! 4) ; on '('
(vim-key "d")
(vim-key "%")
(check "Vim d% deleted balanced sexp '(+ 1 2)'" (string=? (ed.text) "pre  post"))

;; Modifier-only Shift key must not break pending operator
(ed.set-text! "hello world")
(ed.set-cursor-pos! 0)
(vim-key "d")
(send-key ide ed 16777248 "" #f #f #t #f) ; bare Qt::Key_Shift
(vim-key "$")
(check "Vim d + Shift + $ deleted to end of line" (string=? (ed.text) ""))

;; Visual mode (v%y, Vjd, and Visual Enter eval — authentic inclusive Vim visual!)
(ed.set-text! "(+ 10 20) (+ 30 40)")
(ed.set-cursor-pos! 0)
(vim-key "v")
(check "Vim v entered visual state" (eq? (field ide 'vim-state) 'visual))
(vim-key "%") ; inclusive visual selection covers entire '(+ 10 20)'!
(vim-key "y")
(check "Vim visual v%y yanked '(+ 10 20)'" (string=? (field ide 'vim-reg) "(+ 10 20)"))
(check "Vim visual y returned to normal" (eq? (field ide 'vim-state) 'normal))

;; Visual Line mode (V + j + d deletes 2 lines)
(ed.set-text! "a\nb\nc")
(ed.set-cursor-pos! 0)
(vim-key "V")
(vim-key "j")
(vim-key "d")
(check "Vim Vjd deleted first two lines" (string=? (ed.text) "c"))

;; Visual Enter evaluates selected region in REPL
(ed.set-text! "(+ 100 55) (+ 1 1)")
(ed.set-cursor-pos! 0)
(vim-key "v")
(vim-key "%")
(vim-key *IDE-K-RET*)
(check "Vim visual Enter evaluated selected region (+ 100 55) => 155"
       (str-contains? (ro.text) "=> 155"))

;; Leader Lisp eval shortcuts (\e, \c, \l)
(ed.set-text! "(define *vim-eval-ok* 888)\n(+ *vim-eval-ok* 1)")
(ed.set-cursor-pos! 0)
(vim-key "\\")
(vim-key "l")
(check "Vim \\l ran buffer and defined *vim-eval-ok*"
       (try (= *vim-eval-ok* 888) (catch _ #f)))
(check "Vim \\l printed => 889 in REPL" (str-contains? (ro.text) "=> 889"))

(ed.set-text! "(* 9 9)")
(ed.set-cursor-pos! 7)
(vim-key ",")
(vim-key "e")
(check "Vim ,e evaluated sexp => 81" (str-contains? (ro.text) "=> 81"))

;; Ex Command (`:`) mode: :<line>, :eval, :theme, Esc cancel
(ed.set-text! "(define *vim-ex-ok* 1234)\n(+ 1 2)\n(* 3 4)")
(ed.set-cursor-pos! 0)
(vim-key ":")
(check "Vim : entered cmd state" (eq? (field ide 'vim-state) 'cmd))
(vim-key "3")
(vim-key *IDE-K-RET*)
(check "Vim :3 jumped to line 3" (= (ed.cursor-line) 3))

(vim-key ":")
(vim-key "e") (vim-key "v") (vim-key "a") (vim-key "l")
(vim-key *IDE-K-RET*)
(check "Vim :eval executed buffer" (try (= *vim-ex-ok* 1234) (catch _ #f)))

;; Unbound normal key is consumed so stray chars don't alter text
(ed.set-text! "untouched")
(ed.set-cursor-pos! 0)
(check "Vim normal consumes unbound key 'q'" (vim-key "q"))
(check "Vim normal did not modify buffer on unbound key" (string=? (ed.text) "untouched"))

;; ------------------------------------------------------------------
;; 10. Autocomplete, Call-Tips, Live Code Cells (;; %%), & Visual Inspector
;; ------------------------------------------------------------------
;; Global symbol autocomplete
(ed.set-text! "(tensor-matm")
(ed.set-cursor-pos! 12)
(define comp1 (ide.complete-at-cursor!))
(check "autocomplete completed tensor-matm -> tensor-matmul"
       (and (string? comp1) (string=? comp1 "tensor-matmul")
            (string=? (ed.text) "(tensor-matmul")))

;; OOP dot-method autocomplete (`ide.eval-cel` -> `ide.eval-cell!`)
(ed.set-text! "(ide.eval-cel")
(ed.set-cursor-pos! 13)
(define comp2 (ide.complete-at-cursor!))
(check "dot autocomplete completed ide.eval-cel -> ide.eval-cell!"
       (and (string? comp2) (string=? comp2 "ide.eval-cell!")
            (string=? (ed.text) "(ide.eval-cell!")))

;; Inline docstring call-tip updates on enclosing head symbol
(ed.set-text! "(assert-equal 1 ")
(ed.set-cursor-pos! 16)
(ide '%update-calltip!)
(check "call-tip shows live docstring for assert-equal"
       (str-contains? ((field ide 'lbl-calltip) 'text) "assert-equal"))

;; Live `;; %%` Code Cells
(ed.set-text! ";; %% Cell A\n(define *cell-a* 101)\n;; %% Cell B\n(define *cell-b* 202)\n(*cell-b-res)\n")
(ed.set-cursor-pos! 20) ; inside Cell A
(ide.eval-cell!)
(check "eval-cell! executed Cell A" (try (= *cell-a* 101) (catch _ #f)))
(check "eval-cell! did NOT execute Cell B" (try (begin *cell-b* #f) (catch _ #t)))

;; Visual Tensor, Plot & Memory Inspector
(ide.open-inspector!)
(check "inspector window created" (not (not (field ide 'insp-win))))
(ide.inspect-expr! "(tensor-randn '(16 16))")
(check "inspector displayed tensor metadata"
       (str-contains? ((field ide 'insp-meta) 'text) "shape         : (16 16)"))
(ide.eval-code! ":plot (list 1.0 0.5 0.25 0.12 0.06)" "REPL")
(check "REPL :plot rendered numeric curve"
       (str-contains? ((field ide 'insp-meta) 'text) "Live Plot"))
(define imem (ide.inspect-memory!))
(check "inspect-memory! returned GC dict" (dict? imem))

;; Restore Emacs mode before final screenshots
(ide.set-mode! 'emacs)
(ide.inspect-expr! "(tensor-randn '(24 24))")

;; Screenshot rendering check (main IDE + Preferences + Translator + Inspector)
(ide.reset-preferences!)
(ide.translate-source! py-snippet "Python / PyTorch (AST — Fast Offline)")
(ide.show!)
(ide.open-preferences!)
(ide.open-translator!)
(ide.open-inspector!)
(app.process-events)
(app.process-events)
(define tmp-png "/tmp/litorch_ide_unit_test.png")
(define tmp-prefs-png "/tmp/litorch_ide_prefs_unit_test.png")
(define tmp-tr-png "/tmp/litorch_ide_translator_unit_test.png")
(define tmp-insp-png "/tmp/litorch_ide_inspector_unit_test.png")
(check "save-screenshot! succeeded" (ide.save-screenshot! tmp-png))
(check "screenshot PNG exists" (file-exists? tmp-png))
(check "save-prefs-screenshot! succeeded" (ide.save-prefs-screenshot! tmp-prefs-png))
(check "prefs screenshot PNG exists" (file-exists? tmp-prefs-png))
(check "save-translator-screenshot! succeeded" (ide.save-translator-screenshot! tmp-tr-png))
(check "translator screenshot PNG exists" (file-exists? tmp-tr-png))
(check "save-inspector-screenshot! succeeded" (ide.save-inspector-screenshot! tmp-insp-png))
(check "inspector screenshot PNG exists" (file-exists? tmp-insp-png))

(ide.close!)

(println (format "LiTorch IDE tests: ~a passed, ~a failed" *passed* *failed*))
(when (> *failed* 0)
  (error "LiTorch IDE test suite failed"))
