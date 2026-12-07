;; lib/nnlib/activations.scm — Standard Activation Function Modules
;;
;; Provides: ReLU, LeakyReLU, GELU, SiLU, ELU, Tanh, Sigmoid, Softmax, LogSoftmax, Softplus

(define-class ReLU (Module)
  "Rectified Linear Unit activation: max(0, x)."
  (method (forward x) (nn-relu x)))

(define-class LeakyReLU (Module)
  "Leaky ReLU activation: `(LeakyReLU [negative-slope=0.01])`."
  (fields (negative-slope 0.01))
  (constructor args
    (when (pair? args) (setq negative-slope (car args))))
  (method (forward x) (nn-leaky-relu x negative-slope)))

(define-class GELU (Module)
  "Gaussian Error Linear Unit activation (standard in GPT-2 / BERT / ViT)."
  (method (forward x) (nn-gelu x)))

(define-class SiLU (Module)
  "Sigmoid Linear Unit (Swish) activation: x * sigmoid(x) (used in SwiGLU / LLaMA)."
  (method (forward x) (nn-silu x)))

(define-class ELU (Module)
  "Exponential Linear Unit activation: `(ELU [alpha=1.0])`."
  (fields (alpha 1.0))
  (constructor args
    (when (pair? args) (setq alpha (car args))))
  (method (forward x) (nn-elu x alpha)))

(define-class Tanh (Module)
  "Hyperbolic tangent activation."
  (method (forward x) (nn-tanh x)))

(define-class Sigmoid (Module)
  "Logistic sigmoid activation."
  (method (forward x) (nn-sigmoid x)))

(define-class Softmax (Module)
  "Softmax normalization along dimension `dim` (default -1): `(Softmax [dim=-1])`."
  (fields (dim -1))
  (constructor args
    (when (pair? args) (setq dim (car args))))
  (method (forward x) (nn-softmax x dim)))

(define-class LogSoftmax (Module)
  "Log-Softmax along dimension `dim` (default -1): `(LogSoftmax [dim=-1])`."
  (fields (dim -1))
  (constructor args
    (when (pair? args) (setq dim (car args))))
  (method (forward x) (nn-log-softmax x dim)))

(define-class Softplus (Module)
  "Smooth approximation to ReLU: log(1 + exp(x))."
  (method (forward x) (nn-softplus x)))
