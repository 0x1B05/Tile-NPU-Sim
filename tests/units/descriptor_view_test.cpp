#include "execute/descriptor_view.h"

#include <cstdint>
#include <limits>

#include "framework.h"

TEST_CASE(descriptor_view) {
  tile_npu::TileDescriptor matrix{};
  matrix.base_addr = 0x1000;
  matrix.row_stride_bytes = 64;
  matrix.flags = 1;
  tile_npu::DescriptorView matrix_view(matrix);
  check(matrix_view.is_valid(), "matrix descriptor with increment mode is valid");
  check_eq(hex(matrix_view.matrix_element_addr(1, 2).value_or(0)), hex(0x1042),
           "matrix descriptor address calculation");
  const auto matrix_next = matrix_view.incremented_base(2, 3);
  check(matrix_next.has_value(), "matrix descriptor row increment");
  matrix_view.commit_base(*matrix_next);
  check_eq(hex(matrix.base_addr), hex(0x1080), "matrix descriptor increments base address");

  tile_npu::VectorDescriptor vector{};
  vector.base_addr = 0x2000;
  vector.stride_bytes = -4;
  vector.flags = 1;
  tile_npu::VectorDescView vector_view(vector);
  check(vector_view.is_valid(), "vector descriptor with increment mode is valid");
  check_eq(hex(vector_view.vector_element_addr(2).value_or(0)), hex(0x1ff8),
           "vector descriptor signed stride");
  const auto vector_next = vector_view.incremented_base(4);
  check(vector_next.has_value(), "vector descriptor increment");
  vector_view.commit_base(*vector_next);
  check_eq(hex(vector.base_addr), hex(0x1ff0), "vector descriptor decrements base address");

  matrix.flags = 3;
  check(!matrix_view.is_valid(), "descriptor view rejects reserved inc mode");

  tile_npu::TileDescriptor overflow{};
  overflow.base_addr = std::numeric_limits<std::uint64_t>::max();
  tile_npu::DescriptorView overflow_view(overflow);
  check(!overflow_view.matrix_element_addr(0, 1), "descriptor view rejects address overflow");

  tile_npu::TileDescriptor transposed{};
  transposed.base_addr = 0x1000;
  transposed.row_stride_bytes = 16;
  transposed.transform = static_cast<std::uint8_t>(tile_npu::DescriptorTransform::transpose);
  transposed.flags = 1;
  tile_npu::DescriptorView transposed_view(transposed);
  check_eq(hex(transposed_view.incremented_base(2, 3).value_or(0)), hex(0x1030),
           "transposed TM row increment uses cols * row_stride_bytes");
  transposed.flags = 2;
  check_eq(hex(transposed_view.incremented_base(2, 3).value_or(0)), hex(0x1002),
           "transposed TM col increment uses rows * 1 byte");

  tile_npu::AccDescriptor acc{};
  acc.base_addr = 0x3000;
  acc.row_stride_bytes = 64;
  acc.flags = 2;
  tile_npu::DescriptorView acc_view(acc);
  check_eq(hex(acc_view.matrix_element_addr(1, 2).value_or(0)), hex(0x3048),
           "AM element address advances by 4 bytes per column");
  check_eq(hex(acc_view.incremented_base(2, 3).value_or(0)), hex(0x300c),
           "AM col increment advances by 4 * cols bytes");

  tile_npu::TileDescriptor u48_overflow{};
  u48_overflow.base_addr = tile_npu::U48_MAX;
  u48_overflow.flags = 2;
  check(!tile_npu::DescriptorView(u48_overflow).incremented_base(1, 1),
        "increment exceeding u48 rejects");

  tile_npu::VectorDescriptor underflow{};
  underflow.base_addr = 0;
  underflow.stride_bytes = -1;
  tile_npu::VectorDescView underflow_view(underflow);
  check(!underflow_view.vector_element_addr(1), "descriptor view rejects address underflow");
}
