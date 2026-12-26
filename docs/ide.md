# LiTorch IDE (`packages/ide`)

The **LiTorch IDE** is a self-hosted, split-pane graphical development environment written in LiTorch itself using the Qt 6 GUI toolkit (`packages/gui` + `build/liblitorch_qt.so`).

It combines:
- A **Lisp-aware Code Editor** (left pane) with line-number gutter, One-Dark Lisp syntax highlighting, live matching/mismatched `()` / `[]` parenthesis highlighting, Lisp auto-indentation, incremental Find, and an Emacs-style mode line.
- An **Interactive Live REPL** (right pane) sharing the global LiTorch environment, capturing all `println`/`display`/`:p` stdout output, displaying execution timing, and supporting multi-line balanced-paren editing and command history.
- **Three Editing Modes**, switchable on the fly at any time via the toolbar dropdown, `Alt+E`, or the REPL (`:emacs` / `:standard` / `:vim`):
  - **Emacs mode** (`'emacs`) — classic Emacs navigation, mark/kill-ring/yank, S-expression motion, and SLIME/Geiser-style `C-x` / `C-c` evaluation chords.
  - **Standard mode** (`'standard`) — familiar desktop editor shortcuts (`Ctrl+C/X/V/Z/Y/A`, `Ctrl+S/O/N/F`, `Shift+Enter`, `F5`).
  - **Vim mode** (`'vim`) — authentic modal editing (`NORMAL`, `INSERT`, `VISUAL` / `V-LINE`, and `:` Ex command line), counts, operators (`dd`/`yy`/`cc`/`dw`/`d%`), register paste (`p`/`P`), `%` paren matching, and leader Lisp eval shortcuts (`\e`, `\c`, `\l`).

![LiTorch IDE — Code Editor & Interactive REPL](assets/litorch-ide-screenshot-01.png)
*Main LiTorch IDE window: Lisp-highlighted Code Editor with matching-parenthesis highlighting on the left, live stdout-capturing REPL running a PyTorch `TinyMLP` training loop on the right, and quick controls for mode switching, font sizing, preferences, and multi-language translation.*

---

## Launching the IDE

### Standalone (CLI)
```bash
# Launch with default Emacs mode and interactive welcome buffer
./scripts/litorch-ide

# Or directly via ./litorch
./litorch packages/ide/litorch_ide.scm

# Open a specific file in Standard (regular) mode
./scripts/litorch-ide examples/deep-learning/mlp_xor.scm --standard

# Open a specific file in Emacs mode
./scripts/litorch-ide examples/deep-learning/ebm_demo.scm --emacs

# Open a specific file in Vim mode
./scripts/litorch-ide examples/deep-learning/mlp_xor.scm --vim
```

### From an Interactive LiTorch REPL
Because `packages/gui` multiplexes Qt 6 events with the terminal REPL, you can launch the IDE live inside an existing session:
```scheme
(import "ide")
(define ide (litorch-ide))                             ; Emacs mode (default)
(define ide (litorch-ide 'mode 'standard))             ; Standard mode
(define ide (litorch-ide 'mode 'vim))                  ; Vim mode
(define ide (litorch-ide 'file "lib/nnlib/nnlib.scm")) ; Open a file directly
```
Any definitions evaluated in the IDE editor or IDE REPL live in the global LiTorch environment and are immediately accessible from both panes.

---

## Keybindings

### Global Shortcuts (Both Modes)

| Shortcut | Action |
|---|---|
| `Alt+E` | Cycle between **Emacs**, **Standard**, and **Vim** editor modes |
| `F5` | Evaluate entire editor buffer in the live REPL |
| `Tab` | Smart Lisp auto-indent for the current line |
| `Ctrl+=` / `Ctrl++` | Increase font size (+1 pt, synced with toolbar `A+`) |
| `Ctrl+-` | Decrease font size (-1 pt, synced with toolbar `A-`) |
| `Ctrl+,` | Open the **Preferences** panel |
| `Ctrl+Shift+T` | Open the optional **Translate → LiTorch** window |
| `Ctrl+Shift+I` | Open the **Visual Tensor, Plot & Memory Inspector** window |
| `Ctrl+Shift+Enter` | Run the enclosing `;; %%` literate code cell |
| `Alt+/` (or `Ctrl+Space` in Std/Vim) | Live symbol, `obj.method`, and `mod.sym` autocomplete |

### Emacs Mode (`'emacs`)

| Category | Shortcut | Action |
|---|---|---|
| **Motion** | `C-f` / `C-b` | Move forward / backward one character |
| | `C-n` / `C-p` | Move to next / previous line (preserving column) |
| | `C-a` / `C-e` | Move to beginning / end of line |
| | `M-f` / `M-b` | Move forward / backward one word |
| | `C-v` / `M-v` | Page down / page up |
| | `M-<` / `M->` | Jump to beginning / end of buffer |
| | `C-M-f` / `C-M-b` | Jump forward / backward over an S-expression |
| **Mark & Kill-Ring** | `C-SPC` | Set active mark (subsequent motion extends selection) |
| | `C-g` | Keyboard quit (cancel active mark, selection, or chord) |
| | `C-k` | Kill from cursor to end of line (into kill-ring) |
| | `C-w` | Kill selected region (into kill-ring) |
| | `M-w` | Copy selected region to kill-ring & clipboard |
| | `C-y` | Yank (insert) from kill-ring |
| | `C-d` | Delete character forward |
| | `C-t` | Transpose characters around cursor |
| | `C-/` or `C-_` or `C-x u` | Undo |
| | `C-x h` | Mark (select) whole buffer |
| **Evaluation (SLIME-style)** | `C-x C-e` | Evaluate S-expression immediately before cursor |
| | `C-c C-c` | Evaluate enclosing top-level form (`define`, `define-class`, …) |
| | `C-c C-r` | Evaluate selected region (or S-expr before cursor) |
| | `C-c C-l` | Evaluate entire buffer |
| **Files & Panes** | `C-x C-s` | Save current file (prompts Save As if untitled) |
| | `C-x C-f` | Open file dialog |
| | `C-x k` | New empty buffer |
| | `C-s` / `C-r` | Focus Find bar |
| | `C-x o` or `C-c C-z` | Switch keyboard focus between Code Editor and REPL input |

### Vim Mode (`'vim`)

| Category | Shortcut | Action |
|---|---|---|
| **Sub-modes** | `Esc` / `Ctrl+[` | Return to **NORMAL** mode (cancels Visual, pending operator, count, or `:` command) |
| | `i` / `I` / `a` / `A` | Enter **INSERT** mode (before cursor, first non-ws, after cursor, end of line) |
| | `o` / `O` | Open auto-indented line below / above and enter **INSERT** mode |
| | `s` / `S` | Substitute character / line and enter **INSERT** mode |
| | `v` / `V` | Enter character-wise **VISUAL** / line-wise **V-LINE** selection mode |
| | `:` | Enter **Ex Command** mode in the mode line (`:w`, `:e`, `:new`, `:eval`/`:run`, `:<line>`, `:prefs`, `:tr`, `:theme <name>`, `:emacs`, `:standard`) |
| **Motion (with optional count)** | `h` / `j` / `k` / `l` | Move left / down / up / right (e.g. `5j`, `3l`) |
| | `w` / `b` / `e` | Next word start / previous word start / word end |
| | `0` / `^` / `$` | Start of line / first non-whitespace / end of line |
| | `gg` / `G` / `<N>G` | Top of buffer / end of buffer / jump to line `N` |
| | `%` | Jump to matching `()` or `[]` delimiter |
| | `Ctrl+D` / `Ctrl+U`, `Ctrl+F` / `Ctrl+B` | Half-page / full-page down & up |
| | `/` / `n` | Focus Find bar / jump to next match |
| **Editing & Operators** | `x` / `X` / `r<ch>` | Delete char under / before cursor; replace single char |
| | `dd` / `yy` / `cc` | Delete / yank / change line(s) (supports counts: `3dd`, `2yy`) |
| | `D` / `C` / `Y` / `J` | Delete / change to end of line; yank line; join with next line |
| | `d`/`c`/`y` + motion | Operator + motion (`dw`, `db`, `de`, `d$`, `d%`, `cw`, `y%`, …) |
| | `p` / `P` | Paste after / before cursor (linewise or charwise) |
| | `u` / `Ctrl+R` | Undo / Redo |
| | `>>` / `<<` / `==` | Indent right / unindent left / smart Lisp auto-indent |
| **Visual Actions** | `d` / `x` / `y` / `c` / `=` | Delete / yank / change / indent visual selection (e.g. `v%y`, `Vjd`) |
| | `Enter` | Evaluate visually selected region directly in the live REPL |
| **LiTorch Eval (Leader `\` or `,`)** | `\e` / `,e` | Evaluate S-expression before cursor |
| | `\c` / `,c` | Evaluate enclosing top-level form |
| | `\r` / `,r` | Evaluate region or S-expression |
| | `\l` / `,l` / `F5` | Evaluate entire buffer |
| | `\z` / `,z` | Switch focus between Code Editor and REPL |

### Standard / Regular Mode (`'standard`)

| Shortcut | Action |
|---|---|
| `Ctrl+S` | Save current file |
| `Ctrl+O` | Open file dialog |
| `Ctrl+N` | New empty buffer |
| `Ctrl+F` | Focus Find bar |
| `Shift+Enter` | Evaluate selected text, or S-expression before cursor |
| `Ctrl+Enter` / `F5` | Evaluate entire buffer |
| `Ctrl+C` / `Ctrl+X` / `Ctrl+V` | Native Copy / Cut / Paste |
| `Ctrl+Z` / `Ctrl+Y` | Native Undo / Redo |
| `Ctrl+A` | Native Select All |
| Arrow keys / `Shift+Arrows` | Native cursor navigation & selection |

---

## Interactive REPL Pane

- **Multi-line balanced input**: Pressing `Enter` evaluates immediately when parentheses/brackets/strings are balanced; otherwise it inserts a newline and auto-indents. Use `Shift+Enter` to force a newline or `Ctrl+Enter` to force evaluation.
- **History navigation**: Press `Up` (on first line) / `Down` (on last line) or `M-p` / `M-n` to step through command history.
- **Built-in Meta-Commands**:
  - `:help` (or `:h`) — Display quick reference card
  - `:p <expr>` — Pretty-print any evaluated expression, function, class, or PyTorch tensor
  - `:gc` — Display reference-counting GC statistics
  - `:emacs` — Switch editor to Emacs mode
  - `:standard` (or `:std`) — Switch editor to Standard mode
  - `:prefs` (or `:preferences`) — Open the Preferences panel
  - `:translate` (or `:tr`) — Open the optional **Translate → LiTorch** window
  - `:inspect [expr]` — Open the **Visual Tensor, Plot & Memory Inspector** (optionally evaluating & visualizing `expr`)
  - `:plot <expr>` — Plot a 1D Tensor or numeric list directly in the Inspector's `PlotCanvas`
  - `:cell` — Evaluate the enclosing `;; %%` code cell
  - `:theme <name>` — Switch color theme preset live (e.g. `:theme Dracula`, `:theme Light (Emacs)`)
  - `:clear` (or `:cls`) — Clear REPL transcript

---

## Live Autocomplete, Call-Tips, Code Cells & Visual Tensor Inspector

- **Live Inline Call-Tips**: As you move the cursor in the Code Editor, the call-tip bar automatically inspects the symbol or enclosing function call (including `obj.method` and `mod.sym`) and displays its live docstring from `lib/docs.scm`.
- **Live Autocomplete (`Alt+/`, or `Ctrl+Space` in Standard/Vim)**: Completes global symbols (`%global-symbols-with-prefix`), special forms, OOP instance methods/fields after `.`, and imported module bindings—cycling through candidates on repeated presses.
- **Literate `;; %%` Code Cells**: Separate sections of a `.scm` file with `;; %% Cell Title` headers and press **`Ctrl+Shift+Enter`** (or click **`Run Cell`**) to evaluate only the current cell in the live REPL.
- **Visual Tensor, Plot & Memory Inspector (`Inspect...` / `Ctrl+Shift+I` / `:inspect <expr>`)**:
  - Displays shape, dtype, device, `requires-grad`, min/max/mean/std, and values for any `Tensor`, field/method summaries for OOP objects, and live GC + VM profiler statistics (`GC / Profile`).
  - Automatically renders 2D/3D/4D tensors as heatmaps/images and 1D tensors / numeric lists as auto-scaled curves on `PlotCanvas` (also callable programmatically via `(ide.plot! ys "Loss")`).

---

## Optional Translator Window (Python/PyTorch, Natural Language & Other Languages → LiTorch)

Open the side-by-side **Translate to LiTorch** editor window at any time via the toolbar **`Translate...`** button, **`Ctrl+Shift+T`**, or **`:translate`** in the REPL.

![LiTorch IDE — Translate to LiTorch (Side-by-Side PyTorch to LiTorch)](assets/litorch-ide-translator-01.png)
*Side-by-side Translator window translating a PyTorch `ResidualMLP(nn.Module)` into idiomatic LiTorch Scheme and inserting the generated code directly at the main editor's cursor.*

![LiTorch IDE — Translator Input Language & LLM Modes](assets/litorch-ide-translator-02.png)
*Source mode selector supporting Auto-Detect, fast offline PyTorch AST translation, Natural Language, C/C++, Julia, MATLAB/Octave, and Rust/JS/Other via LLM (`dwim`).*

- **Supported Input Modes**:
  - **Auto-Detect**: Detects Python/PyTorch snippets and translates them offline via the fast AST transpiler (`packages/translate` / `scripts/torch2litorch.py`), falling back automatically to the LLM synthesis engine (`packages/dwim` / `agy`) for natural language or other languages.
  - **Python / PyTorch (AST — Fast Offline)**: Direct deterministic PyTorch → LiTorch AST translation.
  - **Natural Language (LLM / DWIM)**, **Python / PyTorch (LLM / DWIM)**, **C / C++**, **Julia**, **MATLAB / Octave**, and **Rust / JS / Other**: Translates using `packages/dwim` with full LiTorch API context + live runtime docstrings and automatic Scheme syntax verification.
- **Side-by-Side Preview & Insertion**:
  - Left pane accepts source input (`Ctrl+Enter` to translate, `Ctrl+Shift+Enter` to translate & insert); includes built-in samples (`Load Sample...`).
  - Right pane shows editable, Lisp syntax-highlighted generated LiTorch code.
  - **`Insert at Cursor`** inserts the generated code directly into the main LiTorch editor at the current cursor position (replacing any active selection), **`Translate & Insert`** translates and inserts in one step, and **`Insert & Eval`** inserts and immediately evaluates it in the live REPL.
  - Automatically syncs live with your active IDE font, font size, and color theme.

---

## Preferences Panel (Fonts, Font Size & Colors)

Customize appearance live with zero restart via:
- **Toolbar controls**: `A-` (decrease font size), live point-size indicator (`11pt`), `A+` (increase font size), and `Prefs...` (opens the Preferences window).
- **Keyboard shortcuts**: `Ctrl+=` / `Ctrl+-` to adjust font size, `Ctrl+,` to open Preferences.
- **REPL commands**: `:prefs` or `:theme <name>`.

Inside the **Preferences** window you can customize:
1. **Font Family & Font Size**: Pick any installed system monospace font (auto-discovered via `qt-list-monospace-fonts`) and set point size (`6–32 pt`) with the spinbox or `A-`/`A+` buttons.
2. **Color Theme Presets**: Choose from **One Dark**, **Dracula**, **Solarized Dark**, **Monokai**, **Gruvbox Dark**, or **Light (Emacs)**.
3. **Individual Colors** (16 customizable entries across **Editor & UI** and **Lisp Syntax Highlighting**): Click any colored swatch to open Qt's native color picker (`QColorDialog`), or edit its `#RRGGBB` hex code directly—changes apply live across both the Code Editor and REPL panes.
4. **Persistence**: Click **Save Preferences** to persist your font, size, theme, and custom colors to `~/.litorch_ide_prefs.scm` (automatically reloaded on next launch), or **Reset Defaults** to restore `Monospace` 11pt + `One Dark`.

---

## Programmatic API & Headless Testing

The `CodeEditor` and `Splitter` widgets in `packages/gui` are also available for any custom Qt 6 LiTorch application:

```scheme
(import "gui")
(define sp (Splitter 'horizontal))
(define ed (CodeEditor #t #t)) ; line-numbers?=#t, lisp-syntax-highlight?=#t
(ed.on-key-press (lambda (key text ctrl? alt? shift?) #f))
```

Run the automated IDE test suite (including Emacs/Standard mode tests, REPL stdout capture, file I/O, and offscreen rendering):
```bash
QT_QPA_PLATFORM=offscreen ./litorch tests/test_ide.scm
QT_QPA_PLATFORM=offscreen ./litorch packages/ide/litorch_ide.scm --smoke-test
```

<!-- doc-nav -->
---

← Previous: [DWIM & PyTorch Translators](translators.md) · [Documentation Index](README.md) · Next: [Qt 6 OOP GUI Toolkit](gui.md) →
