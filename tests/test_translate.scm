;; tests/test_translate.scm — Unit & Cross-Runtime Tests for Bidirectional PyTorch <-> LiTorch Translators

(import "translate")
(import "nnlib")

(println "=== Running test_translate.scm ===")

(define *test-py-bin*
  (if (file-exists? ".venv/bin/python3") ".venv/bin/python3" "python3"))

;; ---- 1. LiTorch -> PyTorch AST tests ----
(define lt-sample-1
  "(import \"nnlib\")
   (define-class MiniMLP (Module)
     (fields fc1 fc2)
     (constructor (d-in d-hid d-out)
       (setq fc1 (Linear d-in d-hid)
             fc2 (Linear d-hid d-out)))
     (method (submodules) (list fc1 fc2))
     (method (forward x)
       (let ((h (nn-relu (fc1 x))))
         (fc2 h))))
   (define (sum-to n)
     (let loop ((i 0) (acc 0))
       (if (<= i n)
           (loop (+ i 1) (+ acc i))
           acc)))
   (define t (tensor-arange 0 10 1))
   (define s (t [2:6]))
   (assert (= (sum-to 10) 55) \"named-let loop\")
   (assert (= (s 'numel) 4) \"slice len\")
   (define net (MiniMLP 4 8 2))
   (define out (net (tensor-randn (list 3 4))))
   (assert (= (car (out 'shape)) 3) \"batch\")
   (println \"LT2PY_OK\")")

(define py-out (litorch->torch lt-sample-1))
(assert (string-contains? py-out "class MiniMLP(nn.Module):") "emits nn.Module subclass")
(assert (string-contains? py-out "while True:") "lowers named let to while True")
(assert (string-contains? py-out "t[2:6]") "lowers bracket slice")
(write-file "/tmp/test_lt2py_unit.py" py-out)
(define py-run (shell-exec (string-append *test-py-bin* " /tmp/test_lt2py_unit.py")))
(assert (= (car py-run) 0) (format "python3 exit nonzero: ~a" py-run))
(assert (string-contains? (cadr py-run) "LT2PY_OK") (format "python3 execution failed: ~a" py-run))
(println "  [PASS] litorch->torch (Module, named-let, slicing, live python3 execution)")

;; ---- 2. LiTorch -> PyTorch with `(import "nnlib" as 'nn)` dot notation & expression hoisting ----
(define lt-sample-2
  "(import \"nnlib\" as 'nn)
   (define x (tensor (list 1.0 -2.0 3.0 -4.0)))
   (define y (+ 1.0 (let ((a (nn.relu x))) (* a 2.0))))
   (assert (tensor-allclose? y (tensor (list 3.0 1.0 7.0 1.0))) \"hoisted let + dot nn.relu\")
   (println \"LT2PY_HOIST_OK\")")

(define py-out-2 (litorch->torch lt-sample-2))
(write-file "/tmp/test_lt2py_unit2.py" py-out-2)
(define py-run-2 (shell-exec (string-append *test-py-bin* " /tmp/test_lt2py_unit2.py")))
(assert (= (car py-run-2) 0) (format "python3 hoist exit nonzero: ~a" py-run-2))
(assert (string-contains? (cadr py-run-2) "LT2PY_HOIST_OK") (format "python3 hoist test failed: ~a" py-run-2))
(println "  [PASS] litorch->torch (dot-notation nnlib + expression hoisting)")

;; ---- 3. PyTorch -> LiTorch via `torch->litorch` & `eval-pytorch` ----
(define py-sample-1
  "import torch
import torch.nn as nn
import torch.nn.functional as F

class ScaleShiftNet(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Linear(dim, dim)
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.gelu(self.fc(x)) * self.scale

def first_gt(xs, thresh):
    for i, v in enumerate(xs):
        if v > thresh:
            return i
    return -1

squares = [k * k for k in range(5) if k % 2 == 0]
assert squares == [0, 4, 16]
assert first_gt([1, 3, 7, 2], 5) == 2
assert first_gt([1, 2, 3], 10) == -1

net = ScaleShiftNet(6)
opt = torch.optim.AdamW(net.parameters(), lr=0.01)
x = torch.randn(4, 6)
y = torch.randn(4, 6)
criterion = nn.MSELoss()
for step in range(5):
    opt.zero_grad()
    loss = criterion(net(x), y)
    loss.backward()
    opt.step()

with torch.no_grad():
    sliced = x[:, 1:4]
    assert sliced.shape == [4, 3]
    val = loss.item()
")

(define lt-gen (torch->litorch py-sample-1))
(assert (string-contains? lt-gen "(define-class ScaleShiftNet (Module)") "emits Module class")
(assert (string-contains? lt-gen "(own-parameters)") "registers nn.Parameter")
(assert (string-contains? lt-gen "(no-grad") "lowers with torch.no_grad()")
(assert (string-contains? lt-gen "[:, 1:4]") "emits PyTorch-style bracket slice")
(eval-pytorch py-sample-1)
(assert (> (length (net 'parameters)) 2) "nn.Parameter + Linear params collected")
(println "  [PASS] torch->litorch & eval-pytorch (Module, nn.Parameter, early return, listcomp, AdamW, slicing)")

(println "=== test_translate.scm PASSED ===")
