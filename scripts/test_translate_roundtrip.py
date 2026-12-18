#!/usr/bin/env python3
"""
scripts/test_translate_roundtrip.py — Live Cross-Runtime Numerical Equivalence Tests

Verifies bit-tight float32 numerical agreement (< 1e-5) between real Python PyTorch
and real `./litorch` across:
  1. PyTorch -> LiTorch (AST): Conv2d + BatchNorm2d + Skip + MaxPool2d + Linear
     (forward output, backward parameter gradients, and Adam optimizer step!)
  2. PyTorch -> LiTorch (`torch.fx` + `.safetensors`): multi-branch nn.Module with
     dynamic Python `__init__` loops & `nn.ModuleList`!
  3. LiTorch -> PyTorch (AST): Residual LayerNorm + GELU MLP with autograd
     (forward output AND backward gradients!)
  4. Full Double Round-Trip: PyTorch -> LiTorch -> PyTorch!
"""

import os
import subprocess
import sys
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
LITORCH_BIN = os.path.join(ROOT_DIR, "litorch")
sys.path.insert(0, SCRIPT_DIR)

from fx2litorch import export_fx_to_litorch, save_safetensors
from torch2litorch import translate_pytorch_to_litorch


def run_cmd(cmd, cwd=ROOT_DIR):
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed ({res.returncode}): {' '.join(cmd)}\n"
            f"--- STDOUT ---\n{res.stdout}\n--- STDERR ---\n{res.stderr}"
        )
    return res.stdout


# ==================== Test 1: PyTorch -> LiTorch AST (Forward + Backward + Adam) ====================

PY_CONV_MODEL = """
import torch
import torch.nn as nn
import torch.nn.functional as F

class MiniResConv(nn.Module):
    def __init__(self, in_ch=3, hidden=6, num_classes=4):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, hidden, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.conv2 = nn.Conv2d(hidden, hidden, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(hidden * 4 * 4, num_classes)

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        h = h + F.relu(self.conv2(h))
        h = self.pool(h).flatten(1)
        return self.fc(h)
"""


def test_pytorch_to_litorch_numerical(tmpdir: str) -> None:
    torch.manual_seed(123)
    ns = {}
    exec(PY_CONV_MODEL, ns)
    py_net = ns["MiniResConv"]()
    py_net.eval()

    x = torch.randn(2, 3, 8, 8)
    y_tgt = torch.randn(2, 4)

    # Save exact initial weights + x + y_tgt to safetensors
    st_path = os.path.join(tmpdir, "conv_weights.safetensors")
    sd = {k: v.clone() for k, v in py_net.state_dict().items()}
    sd["_input_x"] = x.clone()
    sd["_target_y"] = y_tgt.clone()
    save_safetensors(sd, st_path)

    # Reference PyTorch forward, backward, and 1 Adam step
    py_opt = torch.optim.Adam(py_net.parameters(), lr=0.01)
    py_opt.zero_grad()
    py_out = py_net(x)
    py_loss = F.mse_loss(py_out, y_tgt)
    py_loss.backward()
    py_fc_grad = py_net.fc.weight.grad.clone()
    py_opt.step()
    py_out_after = py_net(x).detach()

    # Translate PyTorch -> LiTorch & run in ./litorch
    lt_code = translate_pytorch_to_litorch(PY_CONV_MODEL)
    lt_harness = f"""
{lt_code}
(import "py_compat")
(define sd (safetensors-load "{st_path}"))
(define net (MiniResConv))
(net 'eval!)
(py-load-field-weights! (field net 'conv1) sd "conv1")
(py-load-field-weights! (field net 'bn1)   sd "bn1")
(py-load-field-weights! (field net 'conv2) sd "conv2")
(py-load-field-weights! (field net 'fc)    sd "fc")

(define x (dict-ref sd "_input_x"))
(define y-tgt (dict-ref sd "_target_y"))
(define opt (optim-adam (net 'parameters) 0.01))
(optim-zero-grad! opt)
(define out (net x))
(define loss (nn-mse-loss out y-tgt))
(loss 'backward!)
(define fc-grad (((field (field net 'fc) 'weight) 'grad) 'clone))
(optim-step! opt)
(define out-after ((net x) 'detach))

;; Compare via flat list printout
(println "OUT:" (out '->list))
(println "LOSS:" (loss 'item))
(println "GRAD:" (fc-grad '->list))
(println "AFTER:" (out-after '->list))
"""
    scm_path = os.path.join(tmpdir, "conv_lt.scm")
    with open(scm_path, "w") as f:
        f.write(lt_harness)

    out_txt = run_cmd([LITORCH_BIN, scm_path])
    parsed = _parse_litorch_outputs(out_txt)

    err_fwd = (torch.tensor(parsed["OUT"]) - py_out.detach()).abs().max().item()
    err_loss = abs(parsed["LOSS"] - py_loss.item())
    err_grad = (torch.tensor(parsed["GRAD"]) - py_fc_grad).abs().max().item()
    err_step = (torch.tensor(parsed["AFTER"]) - py_out_after).abs().max().item()

    assert err_fwd < 1e-5, f"Forward mismatch: {err_fwd}"
    assert err_loss < 1e-5, f"Loss mismatch: {err_loss}"
    assert err_grad < 1e-5, f"Grad mismatch: {err_grad}"
    assert err_step < 1e-5, f"Post-Adam mismatch: {err_step}"
    print(
        f"  [PASS] PyTorch -> LiTorch (AST): fwd={err_fwd:.2e} loss={err_loss:.2e} "
        f"grad={err_grad:.2e} post-Adam={err_step:.2e}"
    )


# ==================== Test 2: PyTorch -> LiTorch FX + Safetensors Export ====================


class DynamicBranchNet(nn.Module):
    """Uses Python __init__ loops, ModuleList, LayerNorm, GELU, and skip connections."""

    def __init__(self, dim=12, depth=3):
        super().__init__()
        self.stem = nn.Linear(8, dim)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, dim * 2),
                    nn.GELU(),
                    nn.Linear(dim * 2, dim),
                )
                for _ in range(depth)
            ]
        )
        self.head = nn.Linear(dim, 5)

    def forward(self, x):
        h = self.stem(x)
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h)


def test_fx_to_litorch_numerical(tmpdir: str) -> None:
    torch.manual_seed(77)
    model = DynamicBranchNet(dim=12, depth=3).eval()
    x = torch.randn(3, 8)
    with torch.no_grad():
        py_y = model(x)

    scm_path = os.path.join(tmpdir, "fx_model.scm")
    st_path = os.path.join(tmpdir, "fx_model.safetensors")
    in_st = os.path.join(tmpdir, "fx_in.safetensors")
    export_fx_to_litorch(model, out_scm=scm_path, out_safetensors=st_path, class_name="DynamicBranchNet")
    save_safetensors({"x": x}, in_st)

    driver = os.path.join(tmpdir, "fx_driver.scm")
    with open(driver, "w") as f:
        f.write(
            f'(load "{scm_path}")\n'
            f'(define m (DynamicBranchNet))\n'
            f'(m \'load-safetensors! "{st_path}")\n'
            f'(m \'eval!)\n'
            f'(define x (dict-ref (safetensors-load "{in_st}") "x"))\n'
            f'(define y (no-grad (m x)))\n'
            f'(println "OUT:" (y \'->list))\n'
        )
    out_txt = run_cmd([LITORCH_BIN, driver])
    parsed = _parse_litorch_outputs(out_txt)
    err = (torch.tensor(parsed["OUT"]) - py_y).abs().max().item()
    assert err < 1e-5, f"FX export mismatch: {err}"
    print(f"  [PASS] PyTorch -> LiTorch (torch.fx + safetensors): max_err={err:.2e}")


# ==================== Test 3: LiTorch -> PyTorch (Forward + Backward Numerical) ====================

LT_MODEL = """
(import "nnlib")

(define-class LiTorchBlock (Module)
  (fields norm fc1 fc2)
  (constructor (dim)
    (setq norm (LayerNorm dim)
          fc1  (Linear dim (* 2 dim))
          fc2  (Linear (* 2 dim) dim)))
  (method (submodules) (list norm fc1 fc2))
  (method (forward x)
    (let* ((h (norm x))
           (h (nn-silu (fc1 h)))
           (h (fc2 h)))
      (+ x (* 0.5 h)))))
"""


def test_litorch_to_pytorch_numerical(tmpdir: str) -> None:
    lt_src = os.path.join(tmpdir, "lt_block.scm")
    py_gen = os.path.join(tmpdir, "lt_block.py")
    with open(lt_src, "w") as f:
        f.write(LT_MODEL)

    # Translate LiTorch -> PyTorch using scripts/litorch2torch
    run_cmd([os.path.join(SCRIPT_DIR, "litorch2torch"), lt_src, "-o", py_gen])

    # Load generated Python module & create shared random weights via safetensors
    ns = {}
    with open(py_gen) as f:
        exec(f.read(), ns)
    torch.manual_seed(99)
    py_blk = ns["LiTorchBlock"](10)
    x = torch.randn(3, 10)
    y_tgt = torch.randn(3, 10)

    st_path = os.path.join(tmpdir, "lt_block.safetensors")
    sd = {k: v.clone() for k, v in py_blk.state_dict().items()}
    sd["_x"] = x.clone()
    sd["_y"] = y_tgt.clone()
    save_safetensors(sd, st_path)

    py_out = py_blk(x)
    py_loss = F.mse_loss(py_out, y_tgt)
    py_loss.backward()
    py_g1 = py_blk.fc1.weight.grad.clone()

    # Run original LiTorch code with the exact same weights
    driver = os.path.join(tmpdir, "lt_block_driver.scm")
    with open(driver, "w") as f:
        f.write(
            f'(load "{lt_src}")\n'
            f'(import "py_compat")\n'
            f'(define sd (safetensors-load "{st_path}"))\n'
            f'(define blk (LiTorchBlock 10))\n'
            f'(py-load-field-weights! (field blk \'norm) sd "norm")\n'
            f'(py-load-field-weights! (field blk \'fc1)  sd "fc1")\n'
            f'(py-load-field-weights! (field blk \'fc2)  sd "fc2")\n'
            f'(define x (dict-ref sd "_x"))\n'
            f'(define y (dict-ref sd "_y"))\n'
            f'(define out (blk x))\n'
            f'(define loss (nn-mse-loss out y))\n'
            f'(loss \'backward!)\n'
            f'(println "OUT:" (out \'->list))\n'
            f'(println "GRAD:" (((field (field blk \'fc1) \'weight) \'grad) \'->list))\n'
        )
    out_txt = run_cmd([LITORCH_BIN, driver])
    parsed = _parse_litorch_outputs(out_txt)

    err_fwd = (torch.tensor(parsed["OUT"]) - py_out.detach()).abs().max().item()
    err_grad = (torch.tensor(parsed["GRAD"]) - py_g1).abs().max().item()
    assert err_fwd < 1e-5, f"LT->PY forward mismatch: {err_fwd}"
    assert err_grad < 1e-5, f"LT->PY grad mismatch: {err_grad}"
    print(f"  [PASS] LiTorch -> PyTorch (AST): fwd={err_fwd:.2e} grad={err_grad:.2e}")


# ==================== Test 4: Double Round-Trip (PyTorch -> LiTorch -> PyTorch) ====================


def test_double_roundtrip(tmpdir: str) -> None:
    lt_code = translate_pytorch_to_litorch(PY_CONV_MODEL)
    lt_path = os.path.join(tmpdir, "rt_mid.scm")
    py_rt_path = os.path.join(tmpdir, "rt_back.py")
    with open(lt_path, "w") as f:
        f.write(lt_code)

    run_cmd([os.path.join(SCRIPT_DIR, "litorch2torch"), lt_path, "-o", py_rt_path])

    ns1, ns2 = {}, {}
    exec(PY_CONV_MODEL, ns1)
    with open(py_rt_path) as f:
        exec(f.read(), ns2)

    torch.manual_seed(7)
    m1 = ns1["MiniResConv"]().eval()
    m2 = ns2["MiniResConv"]().eval()
    m2.load_state_dict(m1.state_dict())

    x = torch.randn(2, 3, 8, 8)
    with torch.no_grad():
        y1 = m1(x)
        y2 = m2(x)
    err = (y1 - y2).abs().max().item()
    assert err < 1e-6, f"Round-trip PyTorch->LiTorch->PyTorch mismatch: {err}"
    print(f"  [PASS] Double Round-Trip (PyTorch -> LiTorch -> PyTorch): max_err={err:.2e}")


# ==================== Helper: Parse Scheme nested lists from stdout ====================


def _parse_sexpr_list(s: str):
    tokens = s.replace("(", " ( ").replace(")", " ) ").split()
    pos = 0

    def parse():
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        if tok == "(":
            lst = []
            while tokens[pos] != ")":
                lst.append(parse())
            pos += 1
            return lst
        return float(tok)

    return parse()


def _parse_litorch_outputs(txt: str):
    out = {}
    for line in txt.splitlines():
        for key in ("OUT:", "LOSS:", "GRAD:", "AFTER:"):
            if line.startswith(key):
                payload = line[len(key) :].strip()
                out[key[:-1]] = _parse_sexpr_list(payload)
    return out


def main() -> None:
    print("=== Running Cross-Runtime PyTorch <-> LiTorch Numerical Equivalence Suite ===")
    with tempfile.TemporaryDirectory(prefix="litorch_xlate_") as tmpdir:
        test_pytorch_to_litorch_numerical(tmpdir)
        test_fx_to_litorch_numerical(tmpdir)
        test_litorch_to_pytorch_numerical(tmpdir)
        test_double_roundtrip(tmpdir)
    print("=== ALL CROSS-RUNTIME TRANSLATOR TESTS PASSED ===")


if __name__ == "__main__":
    main()
