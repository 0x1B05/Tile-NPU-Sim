#include "config.h"

#include <cstdint>

#include "framework.h"

namespace {

constexpr std::uint64_t code(tile_npu::DType dtype) { return static_cast<std::uint64_t>(dtype); }

} // namespace

TEST_CASE(config_fields) {
  using tile_npu::ConfigAccessStatus;
  using tile_npu::ConfigField;
  using tile_npu::ConfigRegType;
  tile_npu::State state{};

  check_eq(tile_npu::write_config_field_range(state, ConfigRegType::tc, {.dest = 0},
                                              ConfigField::rows, 7),
           ConfigAccessStatus::success, "write TC rows");
  check_eq(tile_npu::read_config_field(state, ConfigRegType::tc, 0, ConfigField::rows),
           std::uint64_t{7}, "read TC rows");

  check_eq(tile_npu::write_config_field_range(state, ConfigRegType::tc, {.dest = 0},
                                              ConfigField::dtype, code(tile_npu::DType::u8)),
           ConfigAccessStatus::success, "write TC dtype");
  check_eq(state.tc[0].dtype, tile_npu::DType::u8, "TC dtype holds the written enum");
  check_eq(tile_npu::read_config_field(state, ConfigRegType::tc, 0, ConfigField::dtype),
           code(tile_npu::DType::u8), "read TC dtype as its numeric code");

  check_eq(tile_npu::write_config_field_range(state, ConfigRegType::tc, {.dest = 0},
                                              ConfigField::dtype, code(tile_npu::DType::f32)),
           ConfigAccessStatus::invalid_value, "reject dtype from the wrong domain");
  check_eq(tile_npu::write_config_field_range(state, ConfigRegType::tc, {.dest = 0},
                                              ConfigField::dtype, 0x100),
           ConfigAccessStatus::invalid_value, "reject out-of-range dtype code");
  check_eq(state.tc[0].dtype, tile_npu::DType::u8, "rejected config write is non-mutating");

  const auto field = tile_npu::decode_config_field(ConfigRegType::tm, 2);
  check(field.has_value(), "TM field code 2 maps to a field");
  check_eq(*field, ConfigField::flags, "decode TM field code");
  const auto tm_transform = tile_npu::decode_config_field(ConfigRegType::tm, 3);
  check(tm_transform.has_value(), "TM field code 3 maps to transform");
  check_eq(*tm_transform, ConfigField::transform, "decode TM transform field code");
  check(!tile_npu::decode_config_field(ConfigRegType::am, 3).has_value(),
        "reject unsupported AM transform field code");
  check_eq(tile_npu::write_config_field_range(state, ConfigRegType::am, {.dest = 0},
                                              ConfigField::transform, 1),
           ConfigAccessStatus::unsupported_field, "AM rejects transform writes");
  check(!tile_npu::decode_config_field(ConfigRegType::ac, 4).has_value(),
        "reject unsupported AC field code");
  check(!tile_npu::decode_config_field(static_cast<ConfigRegType>(8), 0).has_value(),
        "reject unknown config register type");

  check_eq(tile_npu::write_config_field_range(state, ConfigRegType::tm, {.dest = 0},
                                              ConfigField::row_stride_bytes, UINT64_MAX),
           ConfigAccessStatus::success, "write negative stride");
  check_eq(
      hex(tile_npu::read_config_field(state, ConfigRegType::tm, 0, ConfigField::row_stride_bytes)),
      hex(UINT64_MAX), "preserve signed field bits for cfg.get");
  check_eq(tile_npu::write_config_field_range(state, ConfigRegType::tm, {.dest = 0},
                                              ConfigField::row_stride_bytes, 0x80000000u),
           ConfigAccessStatus::invalid_value, "reject stride outside i32");

  check_eq(tile_npu::write_config_field_range(state, ConfigRegType::tc, {.dest = 0},
                                              ConfigField::rows, 0),
           ConfigAccessStatus::invalid_value, "reject zero TC rows");
  check_eq(state.tc[0].rows, std::uint8_t{7}, "rejected shape write is non-mutating");
  check_eq(tile_npu::write_config_field_range(state, ConfigRegType::vc, {.dest = 0},
                                              ConfigField::len, 0),
           ConfigAccessStatus::invalid_value, "reject zero VC len");
}
