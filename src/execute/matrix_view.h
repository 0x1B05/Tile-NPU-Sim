#pragma once

#include "tile_npu/constants.h"

#include <cstddef>
#include <span>

namespace tile_npu {

// Matrix registers have a fixed physical row pitch even when their active shape is smaller.
// A Vec register uses the same addressing for its single row.
template <typename Element, std::size_t Size> class MatrixView {
  static_assert(Size == MATRIX_ELEMENTS || Size == VECTOR_LANES);

public:
  explicit MatrixView(std::span<Element, Size> storage) : storage_(storage) {}

  std::span<Element> row(std::size_t i) const {
    return storage_.subspan(i * MATRIX_EXTENT, MATRIX_EXTENT);
  }

  Element &at(std::size_t i, std::size_t j) const { return row(i)[j]; }

private:
  std::span<Element, Size> storage_;
};

template <typename Register> auto matrix_view(Register &reg) { return MatrixView{std::span{reg}}; }

} // namespace tile_npu
