;; ============================================================================
;; Mini GPT-2 Causal Transformer Trained on Text (powered by `lib/nnlib`)
;; ============================================================================
;;
;; Uses standard modules from `lib/nnlib/nnlib.scm`:
;;   CharTokenizer, GPT (GPT2), CosineLRScheduler, clip-grad-norm!
;;
;; Run out of the box (auto-selects cuda -> xpu -> cpu):
;;   ./litorch examples/deep-learning/gpt2_text.scm
;;
;; Train on your own text file:
;;   ./litorch examples/deep-learning/gpt2_text.scm --file path/to/text.txt --steps 800 --prompt "The "
;;
;; Interactive REPL:
;;   ./litorch
;;   litorch> (load "examples/deep-learning/gpt2_text.scm")
;;   litorch> (sample "To be, or " 200 0.7 15)
;;   litorch> (help GPT)

(load "lib/nnlib/nnlib.scm")

(torch-manual-seed! 1337)

;; ============================================================================
;; 1. Built-in Public-Domain Text Corpus (Shakespeare Excerpts)
;; ============================================================================

(define *default-corpus*
"HAMLET:
To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles,
And by opposing end them. To die: to sleep;
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to, 'tis a consummation
Devoutly to be wish'd. To die, to sleep;
To sleep: perchance to dream: ay, there's the rub;
For in that sleep of death what dreams may come
When we have shuffled off this mortal coil,
Must give us pause: there's the respect
That makes calamity of so long life.

ROMEO:
But soft, what light through yonder window breaks?
It is the east, and Juliet is the sun.
Arise, fair sun, and kill the envious moon,
Who is already sick and pale with grief,
That thou her maid art far more fair than she.
See how she leans her cheek upon her hand!
O, that I were a glove upon that hand,
That I might touch that cheek!

JULIET:
O Romeo, Romeo! wherefore art thou Romeo?
Deny thy father and refuse thy name;
Or, if thou wilt not, be but sworn my love,
And I'll no longer be a Capulet.
What's in a name? That which we call a rose
By any other name would smell as sweet;
So Romeo would, were he not Romeo call'd,
Retain that dear perfection which he owes
Without that title. Romeo, doff thy name,
And for that name, which is no part of thee,
Take all myself.

PROSPERO:
Our revels now are ended. These our actors,
As I foretold you, were all spirits and
Are melted into air, into thin air:
And, like the baseless fabric of this vision,
The cloud-capp'd towers, the gorgeous palaces,
The solemn temples, the great globe itself,
Yea, all which it inherit, shall dissolve
And, like this insubstantial pageant faded,
Leave not a rack behind. We are such stuff
As dreams are made on, and our little life
Is rounded with a sleep.

MACBETH:
Tomorrow, and tomorrow, and tomorrow,
Creeps in this petty pace from day to day,
To the last syllable of recorded time;
And all our yesterdays have lighted fools
The way to dusty death. Out, out, brief candle!
Life's but a walking shadow, a poor player
That struts and frets his hour upon the stage
And then is heard no more.

SONNET 18:
Shall I compare thee to a summer's day?
Thou art more lovely and more temperate:
Rough winds do shake the darling buds of May,
And summer's lease hath all too short a date:
Sometime too hot the eye of heaven shines,
And often is his gold complexion dimm'd;
And every fair from fair sometime declines,
By chance, or nature's changing course untrimm'd;
But thy eternal summer shall not fade,
Nor lose possession of that fair thou ow'st,
Nor shall death brag thou wander'st in his shade,
When in eternal lines to time thou grow'st:
So long as men can breathe, or eyes can see,
So long lives this, and this gives life to thee.
")

;; ============================================================================
;; 2. CLI Options, Tokenizer & Model Setup
;; ============================================================================

(define (arg-value flag default)
  (let ((hit (member flag *args*)))
    (if (and hit (pair? (cdr hit))) (cadr hit) default)))

(define corpus-file  (arg-value "--file" #f))
(define max-steps    (inexact->exact (string->number (arg-value "--steps" "550"))))
(define prompt-str   (arg-value "--prompt" "To be, or "))
(define dev-override (arg-value "--device" #f))
(define device       (cond ((member "--cpu" *args*) 'cpu)
                           (dev-override (string->symbol dev-override))
                           (else (torch-default-device))))

(define raw-text
  (if corpus-file
      (begin
        (println (format "[Data] Reading corpus from ~a" corpus-file))
        (read-file corpus-file))
      *default-corpus*))

(define tok       (CharTokenizer raw-text))
(define token-ids (tok 'encode raw-text))
(define data-len  (length token-ids))
(define data-t    (tensor token-ids 'dtype 'int64))

;; Model & training hyperparameters
(define block-size 64)
(define batch-size 24)
(define n-layer    3)
(define n-head     4)
(define n-embd     96)
(define dropout    0.0)
(define max-lr     5e-3)
(define min-lr     5e-4)
(define warmup     25)

(define gpt   (GPT (field tok 'vocab-size) block-size n-layer n-head n-embd
                   'dropout dropout 'device device))
(define sched (CosineLRScheduler max-lr min-lr warmup max-steps))
(define trainer
  (Trainer gpt
    'loss-fn      'model-loss
    'optimizer    "AdamW"
    'lr           max-lr
    'betas        '(0.9 0.95)
    'weight-decay 0.01
    'device       device
    'grad-clip    1.0
    'scheduler    sched
    'log-every    50))

(println "=== LiTorch Mini GPT-2 (`lib/nnlib` + generic `Trainer`) ===")
(println (format "Corpus: ~a chars | Vocab: ~a unique chars | Device: ~a"
                 data-len (field tok 'vocab-size) device))
(println (format "Config: ~a layers, ~a heads, d_model=~a, ctx=~a | Params: ~a"
                 n-layer n-head n-embd block-size (gpt 'num-parameters)))

(define (sample-batch)
  "Sample a random mini-batch (X, Y) of shape [batch-size, block-size]."
  (let* ((max-start (- data-len block-size 1))
         (starts ((tensor-randint 0 max-start (list batch-size)) '->list))
         (xs (map (lambda (s) (data-t 'narrow 0 s block-size)) starts))
         (ys (map (lambda (s) (data-t 'narrow 0 (+ s 1) block-size)) starts)))
    (list (tensor-stack xs 0) (tensor-stack ys 0))))

(define (sample prompt . rest)
  "Generate text from the trained GPT model: (sample prompt [max-tokens=160] [temp=0.75] [top-k=15])."
  (let* ((max-toks (if (>= (length rest) 1) (car rest) 160))
         (temp     (if (>= (length rest) 2) (cadr rest) 0.75))
         (topk     (if (>= (length rest) 3) (caddr rest) 15))
         (p-ids    (tok 'encode prompt))
         (out-ids  (gpt 'generate p-ids max-toks temp topk)))
    (tok 'decode out-ids)))

;; ============================================================================
;; 3. Training Loop & Text Generation
;; ============================================================================

(println "\n--- Sample BEFORE training ---")
(println (sample prompt-str 120 0.9 20))

(println "\n--- Training ---")
(trainer 'fit-steps! sample-batch max-steps)

(println "\n--- Sample AFTER training (prompt: \"To be, or \") ---")
(println (sample prompt-str 220 0.7 15))

(println "\n--- Sample AFTER training (prompt: \"ROMEO:\\n\") ---")
(println (sample "ROMEO:\n" 180 0.7 15))

(assert (< (field trainer 'last-train-loss) 0.6) "Mini GPT-2 should converge cleanly on the text corpus")
