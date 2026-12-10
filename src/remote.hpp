#pragma once

#include "eval.hpp"
#include "value.hpp"

#include <string>

namespace litorch {

// Run the binary RPC worker loop on the given raw file descriptors
// (used by `litorch --worker` over local pipes or SSH stdio).
int run_remote_worker(Interpreter& interp, int read_fd, int write_fd);

// Run a TCP RPC server listening on `bind_spec` ("port" or "host:port").
// If `max_clients > 0`, exits cleanly after serving that many client sessions.
int run_remote_server(Interpreter& interp, const std::string& bind_spec, int max_clients = 0);

// Register remote RPC primitives into the global environment.
void register_remote(EnvObj* env);

}  // namespace litorch
