#pragma once

#include "tile_npu/decode.h"

#include <cstddef>
#include <cstdint>

namespace tile_npu {

// INSTPAT-style instruction pattern: '0'/'1' bits must match, '?' is a
// wildcard, spaces are ignored (use them to mirror field boundaries).
struct Pattern {
  std::uint32_t key = 0;
  std::uint32_t mask = 0;

  template <std::size_t N> consteval Pattern(const char (&str)[N]) {
    int bit = 31;
    for (char c : str) {
      if (c == '\0') break;
      if (c == ' ') continue;
      if (c == '0') {
        mask |= std::uint32_t{1} << bit;
      } else if (c == '1') {
        key |= std::uint32_t{1} << bit;
        mask |= std::uint32_t{1} << bit;
      } else if (c != '?') {
        throw "pattern characters must be 0, 1, or ?";
      }
      --bit;
    }
    if (bit != -1) {
      throw "pattern must have exactly 32 bits";
    }
  }

  constexpr bool matches(std::uint32_t word) const { return (word & mask) == key; }
};

using DecodeHandler = std::optional<DecodedInstr> (*)(std::uint32_t word);

struct DecodeEntry {
  Pattern pattern;
  DecodeHandler handler;
};

template <std::size_t N> consteval bool disjoint(const DecodeEntry (&table)[N]) {
  for (std::size_t i = 0; i < N; ++i) {
    const auto &a = table[i].pattern;
    for (std::size_t j = i + 1; j < N; ++j) {
      const auto &b = table[j].pattern;
      // Two patterns overlap unless they disagree on at least one shared fixed bit.
      if (((a.key ^ b.key) & a.mask & b.mask) == 0) return false;
    }
  }
  return true;
}

template <std::size_t N>
std::optional<DecodedInstr> match(const DecodeEntry (&table)[N], std::uint32_t word) {
  for (const auto &entry : table) {
    if (entry.pattern.matches(word)) {
      return entry.handler(word);
    }
  }
  return std::nullopt;
}

} // namespace tile_npu
