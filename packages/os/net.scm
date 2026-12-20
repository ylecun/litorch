;; ============================================================================
;; packages/os/net.scm — POSIX TCP/UDP Sockets, DNS, URL & HTTP/HTTPS Client
;; ============================================================================

(define (dns-resolve host)
  "Resolve hostname to a list of IPv4/IPv6 address strings via POSIX `getaddrinfo`."
  (net-resolve (%os-to-str host)))

;; ==================== Object-Oriented Socket Wrappers ====================

(define-class TcpSocket ()
  "POSIX TCP client/peer socket wrapper with timeout-capable I/O."
  (fields fd closed? peer-host peer-port)

  (constructor (host-or-fd . rest)
    "Connect to `(TcpSocket host port [timeout-sec])` or wrap an accepted fd `(TcpSocket fd 'raw #t ...)`."
    (if (and (integer? host-or-fd) (pair? rest) (eq? (car rest) 'raw))
        (let ((cfg (%os-parse-opts (cdr rest) '((peer-host . "") (peer-port . 0)))))
          (setq fd host-or-fd closed? #f
                peer-host (dict-ref cfg 'peer-host)
                peer-port (dict-ref cfg 'peer-port)))
        (let* ((host (%os-to-str host-or-fd))
               (port (car rest))
               (to-ms (if (>= (length rest) 2) (* 1000.0 (cadr rest)) 10000.0)))
          (setq fd (net-tcp-connect host port to-ms)
                closed? #f
                peer-host host
                peer-port port))))

  (method (send! data) "Send string `data` over the TCP socket; returns byte count." (net-send fd data))
  (method (recv . rest)
    "Receive up to `max-bytes` (default 4096) with optional `timeout` in seconds. Returns string, `\"\"` on EOF, or `#f` on timeout."
    (let ((n (if (>= (length rest) 1) (car rest) 4096))
          (to (if (>= (length rest) 2) (* 1000.0 (cadr rest)) -1.0)))
      (net-recv fd n to)))
  (method (recv-all . rest)
    "Read until peer closes connection (optional per-chunk `timeout` in seconds)."
    (let ((to (if (pair? rest) (* 1000.0 (car rest)) -1.0)))
      (let loop ((chunks '()))
        (let ((c (net-recv fd 8192 to)))
          (if (or (not c) (= (string-length c) 0))
              (string-join (reverse chunks) "")
              (loop (cons c chunks)))))))
  (method (sockname) "Return `(list ip port)` of local socket endpoint." (net-sockname fd))
  (method (peername) "Return `(list ip port)` of remote peer endpoint." (net-peername fd))
  (method (close!)
    "Close this socket."
    (unless closed?
      (set! closed? #t)
      (try (net-close fd) (catch _ #f)))
    #t))

(define-class TcpServer ()
  "POSIX TCP listening server socket."
  (fields fd closed? host port)

  (constructor (p . rest)
    "Bind and listen on port `p` (use `0` for OS-assigned ephemeral port). Options: `'host \"127.0.0.1\"`, `'backlog 64`."
    (let* ((cfg (%os-parse-opts rest '((host . "127.0.0.1") (backlog . 64))))
           (h (dict-ref cfg 'host))
           (bl (dict-ref cfg 'backlog))
           (sfd (net-tcp-listen h p bl))
           (sn (net-sockname sfd)))
      (setq fd sfd closed? #f host (car sn) port (cadr sn))))

  (method (accept . rest)
    "Accept an incoming connection (optional `timeout` in seconds). Returns a `TcpSocket` or `#f` on timeout."
    (let* ((to-ms (if (pair? rest) (* 1000.0 (car rest)) -1.0))
           (res (net-tcp-accept fd to-ms)))
      (if (not res)
          #f
          (TcpSocket (car res) 'raw 'peer-host (cadr res) 'peer-port (caddr res)))))
  (method (close!)
    "Close the listening server socket."
    (unless closed?
      (set! closed? #t)
      (try (net-close fd) (catch _ #f)))
    #t))

(define-class UdpSocket ()
  "POSIX IPv4 UDP datagram socket."
  (fields fd closed?)

  (constructor ()
    (setq fd (net-udp-socket) closed? #f))

  (method (bind! host port)
    "Bind UDP socket to `(host, port)` (port `0` for ephemeral port); returns `(list ip port)`."
    (net-udp-bind fd (%os-to-str host) port)
    (net-sockname fd))
  (method (sendto! data host port)
    "Send datagram string `data` to `(host, port)`; returns byte count."
    (net-udp-sendto fd data (%os-to-str host) port))
  (method (recvfrom . rest)
    "Receive datagram `(list data peer-ip peer-port)` or `#f` on timeout. Args: `[max-bytes [timeout-sec]]`."
    (let ((n (if (>= (length rest) 1) (car rest) 65536))
          (to (if (>= (length rest) 2) (* 1000.0 (cadr rest)) -1.0)))
      (net-udp-recvfrom fd n to)))
  (method (sockname) "Return `(list ip port)`." (net-sockname fd))
  (method (close!)
    "Close UDP socket."
    (unless closed?
      (set! closed? #t)
      (try (net-close fd) (catch _ #f)))
    #t))

;; ==================== URL Parsing & Percent-Encoding ====================

(define (%os-hex-digit n)
  (substring "0123456789ABCDEF" n (+ n 1)))

(define (url-encode s)
  "Percent-encode string `s` for URL query parameters (RFC 3986 unreserved characters kept literal)."
  (let* ((str (%os-to-str s))
         (n (string-length str)))
    (let loop ((i 0) (acc '()))
      (if (>= i n)
          (string-join (reverse acc) "")
          (let ((b (os-byte-at str i)))
            (if (or (and (>= b 65) (<= b 90))
                    (and (>= b 97) (<= b 122))
                    (and (>= b 48) (<= b 57))
                    (= b 45) (= b 46) (= b 95) (= b 126))
                (loop (+ i 1) (cons (substring str i (+ i 1)) acc))
                (loop (+ i 1)
                      (cons (string-append "%" (%os-hex-digit (quotient b 16))
                                           (%os-hex-digit (remainder b 16)))
                            acc))))))))

(define (url-decode s)
  "Decode percent-encoded (`%XX`) and `+`-spaced URL string."
  (let* ((str (os-str-replace (%os-to-str s) "+" " "))
         (n (string-length str)))
    (let loop ((i 0) (acc '()))
      (cond ((>= i n) (string-join (reverse acc) ""))
            ((and (eq? (string-ref str i) #\%) (<= (+ i 3) n))
             (loop (+ i 3) (cons (hex-decode (substring str (+ i 1) (+ i 3))) acc)))
            (else
             (loop (+ i 1) (cons (substring str i (+ i 1)) acc)))))))

(define (url-parse url)
  "Parse URL string into a dict `{scheme, host, port, path, query, fragment}`."
  (let* ((s (%os-to-str url))
         (m (regex-search "^([a-zA-Z][a-zA-Z0-9+.-]*)://([^/:?#]+)(?::([0-9]+))?([^?#]*)(?:\\?([^#]*))?(?:#(.*))?$" s)))
    (unless m (error "url-parse: invalid URL:" s))
    (let* ((gs (dict-ref m 'groups))
           (scheme (os-str-lower (list-ref gs 1)))
           (host (list-ref gs 2))
           (port-s (list-ref gs 3))
           (port (if port-s
                     (string->number port-s)
                     (if (string=? scheme "https") 443 80)))
           (raw-path (list-ref gs 4))
           (path (if (or (not raw-path) (string=? raw-path "")) "/" raw-path))
           (query (or (list-ref gs 5) ""))
           (frag (or (list-ref gs 6) "")))
      (make-dict 'scheme scheme 'host host 'port port
                 'path path 'query query 'fragment frag))))

;; ==================== HTTP/1.1 Client (Native POSIX Sockets + HTTPS via `curl`) ====================

(define (%os-decode-chunked body)
  (let ((n (string-length body)))
    (let loop ((pos 0) (acc '()))
      (let ((eol (os-str-find body "\r\n" pos)))
        (if (not eol)
            (string-join (reverse acc) "")
            (let* ((hex-line (os-str-trim (car (os-str-split (substring body pos eol) ";"))))
                   (sz (fold-left
                         (lambda (a i)
                           (let ((b (os-byte-at hex-line i)))
                             (+ (* a 16)
                                (cond ((and (>= b 48) (<= b 57)) (- b 48))
                                      ((and (>= b 65) (<= b 70)) (+ 10 (- b 65)))
                                      ((and (>= b 97) (<= b 102)) (+ 10 (- b 97)))
                                      (else 0)))))
                         0 (iota (string-length hex-line))))
                   (data-start (+ eol 2)))
              (if (= sz 0)
                  (string-join (reverse acc) "")
                  (let ((data-end (min n (+ data-start sz))))
                    (loop (+ data-end 2)
                          (cons (substring body data-start data-end) acc))))))))))

(define (%os-http-native method url headers body timeout-sec)
  (let* ((u (url-parse url))
         (host (dict-ref u 'host))
         (port (dict-ref u 'port))
         (path (dict-ref u 'path))
         (query (dict-ref u 'query))
         (req-target (if (> (string-length query) 0) (string-append path "?" query) path))
         (hdr-dict (make-dict))
         (has-host? #f)
         (has-ua? #f)
         (has-cl? #f))
    (when (dict? headers)
      (for-each (lambda (k)
                  (let ((lk (os-str-lower k)))
                    (when (string=? lk "host") (set! has-host? #t))
                    (when (string=? lk "user-agent") (set! has-ua? #t))
                    (when (string=? lk "content-length") (set! has-cl? #t))
                    (dict-set! hdr-dict k (dict-ref headers k))))
                (dict-keys headers)))
    (unless has-host?
      (dict-set! hdr-dict "Host" (if (= port 80) host (format "~a:~a" host port))))
    (unless has-ua? (dict-set! hdr-dict "User-Agent" "LiTorch-OS/1.0"))
    (dict-set! hdr-dict "Connection" "close")
    (when (and body (> (string-length body) 0) (not has-cl?))
      (dict-set! hdr-dict "Content-Length" (number->string (string-length body))))
    (let* ((hdr-lines (map (lambda (k) (format "~a: ~a\r\n" k (dict-ref hdr-dict k)))
                           (dict-keys hdr-dict)))
           (req (string-append
                  (os-str-upper (%os-to-str method)) " " req-target " HTTP/1.1\r\n"
                  (string-join hdr-lines "")
                  "\r\n"
                  (or body "")))
           (sock (TcpSocket host port timeout-sec))
           (raw (try (begin
                       (sock 'send! req)
                       (let ((r (sock 'recv-all timeout-sec)))
                         (sock 'close!)
                         r))
                     (catch err
                       (sock 'close!)
                       (error err))))
           (sep (or (os-str-find raw "\r\n\r\n") (os-str-find raw "\n\n")))
           (sep-len (if (and sep (os-str-find raw "\r\n\r\n")) 4 2)))
      (unless sep (error "http-request: malformed HTTP response from" url))
      (let* ((head-str (substring raw 0 sep))
             (raw-body (substring raw (+ sep sep-len) (string-length raw)))
             (hlines (os-str-lines head-str))
             (status-line (car hlines))
             (sp (os-str-split status-line #f))
             (status-code (if (>= (length sp) 2) (or (string->number (cadr sp)) 0) 0))
             (resp-hdrs (make-dict)))
        (for-each
          (lambda (hl)
            (let ((colon (os-str-find hl ":")))
              (when colon
                (dict-set! resp-hdrs
                           (os-str-lower (os-str-trim (substring hl 0 colon)))
                           (os-str-trim (substring hl (+ colon 1) (string-length hl)))))))
          (cdr hlines))
        (let* ((te (os-str-lower (dict-ref resp-hdrs "transfer-encoding" "")))
               (final-body (if (os-str-find te "chunked")
                               (%os-decode-chunked raw-body)
                               raw-body)))
          (make-dict 'status status-code
                     'ok? (and (>= status-code 200) (< status-code 300))
                     'headers resp-hdrs
                     'body final-body
                     'url url))))))

(define (%os-http-curl method url headers body timeout-sec)
  (let ((argv (list "curl" "-sS" "-i" "-L" "-X" (os-str-upper (%os-to-str method))
                    "--max-time" (number->string (round timeout-sec)))))
    (when (dict? headers)
      (for-each (lambda (k)
                  (set! argv (append argv (list "-H" (format "~a: ~a" k (dict-ref headers k))))))
                (dict-keys headers)))
    (when (and body (> (string-length body) 0))
      (set! argv (append argv (list "--data-binary" "@-"))))
    (set! argv (append argv (list url)))
    (let* ((res (run argv 'input body 'timeout (+ timeout-sec 2.0) 'check? #t))
           (raw (res 'stdout))
           ;; When following redirects, curl outputs multiple header blocks; take the last one.
           (blocks (let loop ((cur raw))
                     (let ((sep (os-str-find cur "\r\n\r\n")))
                       (if (not sep)
                           (list cur "")
                           (let ((h (substring cur 0 sep))
                                 (rest (substring cur (+ sep 4) (string-length cur))))
                             (if (os-str-starts-with? rest "HTTP/")
                                 (loop rest)
                                 (list h rest)))))))
           (hlines (os-str-lines (car blocks)))
           (sp (if (pair? hlines) (os-str-split (car hlines) #f) '()))
           (code (if (>= (length sp) 2) (or (string->number (cadr sp)) 0) 0))
           (rh (make-dict)))
      (when (pair? hlines)
        (for-each (lambda (hl)
                    (let ((colon (os-str-find hl ":")))
                      (when colon
                        (dict-set! rh
                                   (os-str-lower (os-str-trim (substring hl 0 colon)))
                                   (os-str-trim (substring hl (+ colon 1) (string-length hl)))))))
                  (cdr hlines)))
      (make-dict 'status code 'ok? (and (>= code 200) (< code 300))
                 'headers rh 'body (cadr blocks) 'url url))))

(define (http-request method url . rest)
  "Perform an HTTP/HTTPS request.
Uses native POSIX TCP sockets for `http://` and automatic `curl` TLS backend for `https://`.
Options: `'headers (dict)`, `'body (string)`, `'query (dict)`, `'timeout 15.0` (seconds).
Returns dict `{status, ok?, headers, body, url}`."
  (let* ((cfg (%os-parse-opts rest '((headers . #f) (body . #f) (query . #f) (timeout . 15.0))))
         (qdict (dict-ref cfg 'query))
         (full-url
          (if (and qdict (dict? qdict) (> (dict-length qdict) 0))
              (let ((qs (string-join
                          (map (lambda (k)
                                 (string-append (url-encode k) "=" (url-encode (%os-to-str (dict-ref qdict k)))))
                               (dict-keys qdict))
                          "&")))
                (string-append url (if (os-str-find url "?") "&" "?") qs))
              url))
         (u (url-parse full-url)))
    (if (string=? (dict-ref u 'scheme) "https")
        (%os-http-curl method full-url (dict-ref cfg 'headers) (dict-ref cfg 'body) (dict-ref cfg 'timeout))
        (%os-http-native method full-url (dict-ref cfg 'headers) (dict-ref cfg 'body) (dict-ref cfg 'timeout)))))

(define (http-get url . rest)
  "Send an HTTP/HTTPS GET request; returns response dict `{status, ok?, headers, body, url}`."
  (apply http-request "GET" url rest))

(define (http-post url . rest)
  "Send an HTTP/HTTPS POST request; accepts `'body`, `'headers`, `'query`, `'timeout`."
  (apply http-request "POST" url rest))

(define (http-put url . rest)
  "Send an HTTP/HTTPS PUT request."
  (apply http-request "PUT" url rest))

(define (http-delete url . rest)
  "Send an HTTP/HTTPS DELETE request."
  (apply http-request "DELETE" url rest))

(define (http-download url dest-path . rest)
  "Download `url` to local file `dest-path` and return response metadata dict."
  (let ((resp (apply http-get url rest)))
    (unless (dict-ref resp 'ok?)
      (error (format "http-download: HTTP ~a for ~a" (dict-ref resp 'status) url)))
    (os-write-bytes (%os-to-str dest-path) (dict-ref resp 'body))
    resp))
