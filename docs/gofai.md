# GOFAI Symbolic & Neuro-Symbolic Inference Engine (`packages/gofai`)

`packages/gofai` implements a complete classical AI (**Good Old-Fashioned AI**) inference suite in idiomatic LiTorch Scheme — including a **neuro-symbolic differentiable logic** bridge that lets PyTorch gradients flow directly through symbolic Horn-clause derivations.

Load via:
```scheme
(import "gofai")
```

---

## 1. Robinson Unification & Logic Variables

Logic variables are symbols starting with `?` (`?x`, `?who`, `?parent`); `?_` is an anonymous wildcard.

```scheme
(unify '(f ?x ?x) '(f (g ?y) (g 42)))   ; => ((?y . 42) (?x . (g ?y)))
(unify '?x '(f ?x))                     ; => #f  (occurs-check prevents infinite terms)
(substitute '(?x ?y) s)                 ; => ((g 42) 42)
```

Functions: `lvar?`, `wildcard?`, `walk`, `occurs?`, `unify`, `substitute`, `collect-lvars`, `ground?`, `rename-vars`.

---

## 2. Prolog-Style Backward Chaining (`KnowledgeBase`)

Supports Horn-clause facts & rules, SLD resolution, `and`/`or`/`not` (negation as failure), arithmetic `(is ?z (+ ?x ?y))`, comparisons (`<`, `<=`, `>`, `>=`, `=`, `!=`), `member`, cycle protection on cyclic graphs, and full derivation proof trees via `explain`:

```scheme
(define kb (KnowledgeBase))
(kb 'fact! '(parent tom bob))
(kb 'fact! '(parent bob ann))
(kb 'rule! '(grandparent ?x ?z) '(parent ?x ?y) '(parent ?y ?z) 'name "gp-rule")

(kb 'query '(grandparent tom ?who))     ; => (((?who . ann)))
(kb 'prove? '(grandparent tom ann))     ; => #t
(kb 'explain '(grandparent tom ann))    ; => full derivation proof tree
```

---

## 3. Forward Chaining, MYCIN Certainty Factors & Differentiable Soft-Logic

`(kb 'forward-chain! ['max-iters 50] ['t-norm 'product|'godel|'lukasiewicz])` runs fixpoint production-rule firing with refraction (each rule/premise binding fires once) and MYCIN / fuzzy-OR evidence combination across multiple supporting rules. `(kb 'why fact)` explains provenance.

### Neuro-Symbolic Differentiable Logic (PyTorch + Horn Rules)
Because `fuzzy-and`, `fuzzy-or`, `fuzzy-not`, and `fuzzy-implies` work seamlessly on **PyTorch `Tensor` truth values**, you can feed neural network probabilities as base fact certainties, run `(kb 'forward-chain!)`, and backpropagate directly through symbolic rules into neural weights:

```scheme
(define probs (nn-sigmoid (encoder x)))
(kb 'fact! '(has-wings obj)    ((probs 'select 0 0) 'select 0 0))
(kb 'fact! '(has-feathers obj) ((probs 'select 0 0) 'select 0 1))
(kb 'rule! '(is-bird ?o) '(has-wings ?o) '(has-feathers ?o) 'cf 0.95)
(kb 'forward-chain! 't-norm 'product)

(define loss (** (- 1.0 (kb 'fact-cf '(is-bird obj))) 2.0))
(loss 'backward!)  ; exact gradients flow through symbolic rules into `encoder`!
```

---

## 4. Constraint Satisfaction Problem Solver (`CSPSolver`)

Finite-domain CSP solver with **AC-3 arc consistency** and **MRV (Minimum Remaining Values)** backtracking search (supporting unary, binary, `add-all-different!`, and arbitrary n-ary constraints):

```scheme
(define csp (CSPSolver))
(for-each (lambda (r) (csp 'add-var! r '(red green blue))) '(WA NT SA Q NSW V T))
(csp 'add-constraint! '(WA NT) (lambda (a b) (not (eq? a b))))
;; ...
(define sol (csp 'solve-one))  ; => Dict mapping each region to a valid color
```

---

## 5. Classical STRIPS Planner (`STRIPSPlanner`)

Action-schema planner supporting **BFS** and **A\*** search (automatically grounding preconditions/add/delete lists via unification):

```scheme
(define bw (STRIPSPlanner))
(bw 'add-action! 'stack '(?x ?y)
    '((holding ?x) (clear ?y))
    '((on ?x ?y) (clear ?x) (handempty))
    '((holding ?x) (clear ?y))
    'neq '((?x ?y)))
;; ...
(define res (bw 'plan init-state goal-facts 'strategy 'astar))
(dict-ref res 'plan)  ; => optimal sequence of ground actions
```

---

## 6. Minsky Frame-Based Semantic Network (`FrameKB`)

Supports multiple `is-a` inheritance, default slots, slot overrides, and procedural `if-needed` demons:

```scheme
(define fkb (FrameKB))
(fkb 'define-frame! 'bird '(animal) 'legs 2 'can-fly #t)
(fkb 'define-frame! 'penguin '(bird) 'can-fly #f)
(fkb 'slot-get 'penguin 'legs)     ; => 2  (inherited from bird)
(fkb 'slot-get 'penguin 'can-fly)  ; => #f (overridden by penguin)
```

---

## Demo & Tests

```bash
./litorch examples/algorithms/gofai_demo.scm
./litorch tests/test_gofai.scm
```

<!-- doc-nav -->
---

← Previous: [Sym, Control/MPC, PPL & Z3](advanced_libraries.md) · [Documentation Index](README.md) · Next: [Lean 4 & Proof World Model](lean.md) →
