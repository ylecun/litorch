;; packages/remote_session/package.scm — Remote Interactive Session Package Manifest

((name . "remote_session")
 (version . "1.0.0")
 (description . "Start and control remote LiTorch GPU training & simulation sessions over SSH, Slurm, TCP, or local subprocess from a local Live REPL with real-time local Qt 6 interactive graphics, metric plots, tensor frame streaming, and live parameter controls")
 (entry . "init.scm")
 (dependencies . ("plot" "gui"))
 (author . "LiTorch"))
