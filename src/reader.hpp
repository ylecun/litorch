#pragma once

#include "value.hpp"

#include <string>
#include <vector>

namespace litorch {

// Parse all S-expressions from source text.
std::vector<Val> read_all(const std::string& source, const std::string& filename = "<input>");

// Parse a single S-expression from source text.
Val read_one(const std::string& source);

// Check whether brackets/parentheses/strings are balanced (used by multiline REPL).
// Returns 0 if balanced, >0 if more closing delimiters needed, <0 if unbalanced extra closer.
int check_parens_balance(const std::string& source);

}  // namespace litorch
