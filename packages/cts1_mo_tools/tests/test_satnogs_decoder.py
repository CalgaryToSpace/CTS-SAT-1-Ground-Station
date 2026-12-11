import hashlib
import json
import math
import struct
from typing import Any

import polars as pl
import pytest
from cts1_mo_tools.cts1_decode_satnogs_packets import (
    _PACKET_DECODERS,  # pyright: ignore[reportPrivateUsage]
    _PACKET_MIN_PAYLOAD_SIZES,  # pyright: ignore[reportPrivateUsage]
    ADCS_ENABLED_BITS,
    ADCS_ERROR_BITS,
    ADCS_FLAG_BITS,
    BEACON_EXTENDED_TOTAL_STRUCT_SIZE,
    BEACON_EXTENDED_V5PLUS_TOTAL_STRUCT_SIZE,
    BEACON_FIXED_SIZE,
    BEACON_TOTAL_STRUCT_SIZE,
    BESTXYZ_BODY_FMT,
    BESTXYZ_BODY_SIZE,
    BULK_DOWNLINK_HEADER_FMT,
    BULK_DOWNLINK_HEADER_SIZE,
    CSP_HEADER_SIZE,
    END_MESSAGE_SIZE,
    EXTENDED_FMT,
    FIXED_FMT,
    FRIENDLY_MESSAGE_SIZE,
    GNSS_DOWNLINK_HEADER_FMT,
    NOVATEL_HEADER_FMT,
    NOVATEL_HEADER_SIZE,
    PACKET_TYPE_MAP,
    PACKET_TYPE_MAP_INV,
    TCMD_RESPONSE_HEADER_FMT,
    TCMD_RESPONSE_HEADER_SIZE,
    V5PLUS_FIELDS_SIZE,
    V5PLUS_FMT,
    convert_obc_adc_battery_voltage_to_percent,
    crc32c,
    decode_adcs_current_state_1,
    decode_beacon_basic_packet,
    decode_beacon_extended_packet,
    decode_beacon_extended_v5plus_packet,
    decode_bulk_file_downlink_packet,
    decode_gnss_bestxyzb_sample_packet,
    decode_log_message_packet,
    decode_packet_safe,
    decode_tcmd_response_packet,
    decode_to_df,
    e,
    ecef_to_geodetic,
    is_packet_too_short,
    novatel_crc32,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DUMMY_CSP = b"\xaa\xbb\xcc\xdd"  # 4-byte CSP header (content irrelevant to tests)


def _make_beacon_payload(  # noqa: PLR0913
    *,
    packet_type: int = 0x01,
    satellite_name: bytes = b"CTS1",
    active_rf_switch_antenna: int = 1,
    active_rf_switch_control_mode: int = 0,
    uptime_ms: int = 5_000,
    duration_since_last_uplink_ms: int = 1_000,
    unix_epoch_time_ms: int = 1_700_000_000_000,
    last_time_sync_source_enum: int = 1,
    is_fs_mounted: int = 1,
    total_tcmd_queued_count: int = 10,
    pending_queued_tcmd_count: int = 2,
    total_beacon_count_since_boot: int = 42,
    eps_mode_enum: int = 1,
    eps_reset_cause_enum: int = 0,
    eps_uptime_sec: int = 4,
    eps_error_code: int = 0,
    eps_battery_voltage_mV: int = 4000,  # noqa: N803
    eps_battery_percent: int = 80,
    eps_battery_temperature_0_cC: int = 2500,  # noqa: N803
    eps_battery_temperature_1_cC: int = 2600,  # noqa: N803
    eps_total_fault_count: int = 0,
    eps_enabled_channels_bitfield: int = 0xFFFFFFFF,
    eps_total_pcu_power_input_cW: int = 500,  # noqa: N803
    eps_total_pcu_power_output_cW: int = 450,  # noqa: N803
    eps_total_avg_pcu_power_input_cW: int = 490,  # noqa: N803
    eps_total_avg_pcu_power_output_cW: int = 440,  # noqa: N803
    obc_temperature_cC: int = 2000,  # noqa: N803
    reboot_reason: int = 4,
    cts1_operation_state: int = 2,
    rbf_pin_state: int = 1,
    mpi_rx_mode_enum: int = 0,
    mpi_transceiver_state_enum: int = 0,
    mpi_last_reason_for_stopping_enum: int = 0,
    gnss_uart_interrupt_enabled: int = 1,
    gnss_rx_mode_enum: int = 0,
    friendly_message: bytes = b"Hello from CTS-SAT-1",
    end_sentinel: bytes = b"END\x00",
) -> bytes:
    """Build a valid BEACON_BASIC payload (no CSP header)."""
    fixed = struct.pack(
        FIXED_FMT,
        packet_type,
        satellite_name,
        active_rf_switch_antenna,
        active_rf_switch_control_mode,
        uptime_ms,
        duration_since_last_uplink_ms,
        unix_epoch_time_ms,
        last_time_sync_source_enum,
        is_fs_mounted,
        total_tcmd_queued_count,
        pending_queued_tcmd_count,
        total_beacon_count_since_boot,
        eps_mode_enum,
        eps_reset_cause_enum,
        eps_uptime_sec,
        eps_error_code,
        eps_battery_voltage_mV,
        eps_battery_percent,
        eps_battery_temperature_0_cC,
        eps_battery_temperature_1_cC,
        eps_total_fault_count,
        eps_enabled_channels_bitfield,
        eps_total_pcu_power_input_cW,
        eps_total_pcu_power_output_cW,
        eps_total_avg_pcu_power_input_cW,
        eps_total_avg_pcu_power_output_cW,
        obc_temperature_cC,
        reboot_reason,
        cts1_operation_state,
        rbf_pin_state,
        mpi_rx_mode_enum,
        mpi_transceiver_state_enum,
        mpi_last_reason_for_stopping_enum,
        gnss_uart_interrupt_enabled,
        gnss_rx_mode_enum,
    )
    fm = friendly_message.ljust(FRIENDLY_MESSAGE_SIZE, b"\x00")[:FRIENDLY_MESSAGE_SIZE]
    return fixed + fm + end_sentinel


def _make_extended_payload(  # noqa: PLR0913
    *,
    packet_type: int = 0x20,
    friendly_message: bytes = b"Hello from CTS-SAT-1",
    end_version_number: bytes = b" X2\x00",
    obc_active_oscillator_MHz: int = 25,  # noqa: N803
    obc_adc_battery_voltage_mV: int = 7400,  # noqa: N803
    mpi_last_temperature_C: int = -99,  # noqa: N803
    eps_pcu_ch0_volt_in_mppt_mV: int = 5000,  # noqa: N803
    eps_pcu_ch0_curr_in_mppt_mA: int = 100,  # noqa: N803
    eps_pcu_ch0_curr_ou_mppt_mA: int = 90,  # noqa: N803
    eps_pcu_ch1_volt_in_mppt_mV: int = 5000,  # noqa: N803
    eps_pcu_ch1_curr_in_mppt_mA: int = 100,  # noqa: N803
    eps_pcu_ch1_curr_ou_mppt_mA: int = 90,  # noqa: N803
    eps_pcu_ch2_volt_in_mppt_mV: int = 5000,  # noqa: N803
    eps_pcu_ch2_curr_in_mppt_mA: int = 100,  # noqa: N803
    eps_pcu_ch2_curr_ou_mppt_mA: int = 90,  # noqa: N803
    eps_pcu_ch3_volt_in_mppt_mV: int = 5000,  # noqa: N803
    eps_pcu_ch3_curr_in_mppt_mA: int = 100,  # noqa: N803
    eps_pcu_ch3_curr_ou_mppt_mA: int = 90,  # noqa: N803
    eps_battery_pack_status_bitfield: int = 0x8000,
    eps_total_avg_net_battery_power_cW: int = -50,  # noqa: N803
    eps_total_avg_power_distributed_cW: int = 300,  # noqa: N803
    adcs_current_state_1: bytes = b"\x01\x02\x03\x04\x05\x06",
    adcs_raw_css_1: int = 10,
    adcs_raw_css_2: int = 20,
    adcs_raw_css_3: int = 30,
    adcs_raw_css_4: int = 40,
    adcs_raw_css_5: int = 50,
    adcs_raw_css_6: int = 60,
    adcs_raw_css_7: int = 70,
    adcs_raw_css_9: int = 90,
    adcs_magnetic_field_x_T_en8: int = 100,  # noqa: N803
    adcs_magnetic_field_y_T_en8: int = -100,  # noqa: N803
    adcs_magnetic_field_z_T_en8: int = 200,  # noqa: N803
    adcs_angular_rate_norm_cdeg_per_sec: int = 150,
    adcs_estimated_rate_x_cdeg_per_sec: int = 10,
    adcs_estimated_rate_y_cdeg_per_sec: int = -10,
    adcs_estimated_rate_z_cdeg_per_sec: int = 20,
    adcs_estimated_roll_angle_cdeg: int = 500,
    adcs_estimated_pitch_angle_cdeg: int = -500,
    adcs_estimated_yaw_angle_cdeg: int = 1000,
    **beacon_kwargs: Any,
) -> bytes:
    """Build a valid BEACON_EXTENDED payload (no CSP header)."""
    basic = _make_beacon_payload(
        packet_type=packet_type,
        friendly_message=friendly_message,
        end_sentinel=end_version_number,
        **beacon_kwargs,
    )
    extended = struct.pack(
        EXTENDED_FMT,
        obc_active_oscillator_MHz,
        obc_adc_battery_voltage_mV,
        mpi_last_temperature_C,
        eps_pcu_ch0_volt_in_mppt_mV,
        eps_pcu_ch0_curr_in_mppt_mA,
        eps_pcu_ch0_curr_ou_mppt_mA,
        eps_pcu_ch1_volt_in_mppt_mV,
        eps_pcu_ch1_curr_in_mppt_mA,
        eps_pcu_ch1_curr_ou_mppt_mA,
        eps_pcu_ch2_volt_in_mppt_mV,
        eps_pcu_ch2_curr_in_mppt_mA,
        eps_pcu_ch2_curr_ou_mppt_mA,
        eps_pcu_ch3_volt_in_mppt_mV,
        eps_pcu_ch3_curr_in_mppt_mA,
        eps_pcu_ch3_curr_ou_mppt_mA,
        eps_battery_pack_status_bitfield,
        eps_total_avg_net_battery_power_cW,
        eps_total_avg_power_distributed_cW,
        adcs_current_state_1,
        adcs_raw_css_1,
        adcs_raw_css_2,
        adcs_raw_css_3,
        adcs_raw_css_4,
        adcs_raw_css_5,
        adcs_raw_css_6,
        adcs_raw_css_7,
        adcs_raw_css_9,
        adcs_magnetic_field_x_T_en8,
        adcs_magnetic_field_y_T_en8,
        adcs_magnetic_field_z_T_en8,
        adcs_angular_rate_norm_cdeg_per_sec,
        adcs_estimated_rate_x_cdeg_per_sec,
        adcs_estimated_rate_y_cdeg_per_sec,
        adcs_estimated_rate_z_cdeg_per_sec,
        adcs_estimated_roll_angle_cdeg,
        adcs_estimated_pitch_angle_cdeg,
        adcs_estimated_yaw_angle_cdeg,
    )
    return basic + extended


def _make_v5plus_payload(  # noqa: PLR0913
    *,
    packet_type: int = 0x21,
    end_version_number: bytes = b" X5\x00",
    distinct_tcmds_pending: int = 3,
    duration_since_last_time_sync_sec: int = 1234,
    adcs_wheel_speed_x_rpm: int = 0,
    adcs_wheel_speed_y_rpm: int = -1500,
    adcs_wheel_speed_z_rpm: int = 0,
    adcs_pointing_error_cdeg: int = 250,
    adcs_innovation_vector_x_en4: int = 12,
    adcs_innovation_vector_y_en4: int = -34,
    adcs_innovation_vector_z_en4: int = 0,
    adcs_estimated_gyro_bias_x_mdeg_per_sec: int = 5,
    adcs_estimated_gyro_bias_y_mdeg_per_sec: int = -7,
    adcs_estimated_gyro_bias_z_mdeg_per_sec: int = 0,
    gnss_power_consumed_cW: int = 0,  # noqa: N803
    adcs_total_power_consumed_cW: int = 120,  # noqa: N803
    eps_pcu_ch4_volt_in_mppt_mV: int = 5000,  # noqa: N803
    eps_pcu_ch4_curr_in_mppt_mA: int = 100,  # noqa: N803
    eps_pcu_ch4_curr_ou_mppt_mA: int = 90,  # noqa: N803
    bulk_downlink_file_path_sha256_prefix: bytes = b"\x00\x00\x00",
    reserved_v5: bytes = b"\x00" * 7,
    **extended_kwargs: Any,
) -> bytes:
    """Build a valid BEACON_EXTENDED_V5PLUS payload (no CSP header)."""
    v5_fields = struct.pack(
        V5PLUS_FMT,
        distinct_tcmds_pending,
        duration_since_last_time_sync_sec,
        adcs_wheel_speed_x_rpm,
        adcs_wheel_speed_y_rpm,
        adcs_wheel_speed_z_rpm,
        adcs_pointing_error_cdeg,
        adcs_innovation_vector_x_en4,
        adcs_innovation_vector_y_en4,
        adcs_innovation_vector_z_en4,
        adcs_estimated_gyro_bias_x_mdeg_per_sec,
        adcs_estimated_gyro_bias_y_mdeg_per_sec,
        adcs_estimated_gyro_bias_z_mdeg_per_sec,
        gnss_power_consumed_cW,
        adcs_total_power_consumed_cW,
        eps_pcu_ch4_volt_in_mppt_mV,
        eps_pcu_ch4_curr_in_mppt_mA,
        eps_pcu_ch4_curr_ou_mppt_mA,
        bulk_downlink_file_path_sha256_prefix,
        reserved_v5,
    )
    # The v5+ fields sit exactly where v2-v4 put the friendly message.
    return _make_extended_payload(
        packet_type=packet_type,
        friendly_message=v5_fields,
        end_version_number=end_version_number,
        **extended_kwargs,
    )


def _make_tcmd_payload(  # noqa: PLR0913
    *,
    packet_type: int = 0x04,
    ts_sent: int = 12345678,
    response_code: int = 0,
    duration_ms: int = 50,
    response_seq_num: int = 0,
    response_max_seq_num: int = 0,
    data: bytes = b"OK",
) -> bytes:
    header = struct.pack(
        TCMD_RESPONSE_HEADER_FMT,
        packet_type,
        ts_sent,
        response_code,
        duration_ms,
        response_seq_num,
        response_max_seq_num,
    )
    return header + data


def _make_bulk_payload(
    *,
    packet_type: int = 0x10,
    file_offset: int = 0,
    data: bytes = b"\xde\xad\xbe\xef",
) -> bytes:
    header = struct.pack(BULK_DOWNLINK_HEADER_FMT, packet_type, file_offset)
    return header + data


def _make_log_payload(*, message: bytes = b"System boot complete") -> bytes:
    return bytes([0x03]) + message + b"\x00"


# ---------------------------------------------------------------------------
# Tests for the `e()` helper
# ---------------------------------------------------------------------------


class TestEnumHelper:
    def test_known_value(self) -> None:
        assert e({1: "ONE"}, 1) == "ONE"

    def test_unknown_value(self) -> None:
        assert e({1: "ONE"}, 99) == "UNKNOWN(99)"

    def test_zero_known(self) -> None:
        assert e({0: "ZERO"}, 0) == "ZERO"


# ---------------------------------------------------------------------------
# Tests for decode_beacon_basic_packet
# ---------------------------------------------------------------------------


class TestDecodeBeaconBasic:
    def _valid(self, **kwargs: Any) -> dict[str, Any]:
        return decode_beacon_basic_packet(_make_beacon_payload(**kwargs))

    def test_packet_type_label(self) -> None:
        result = self._valid()
        assert result["packet_type"] == "BEACON_BASIC"

    def test_satellite_name(self) -> None:
        result = self._valid(satellite_name=b"CTS1")
        assert result["satellite_name"] == "CTS1"

    def test_uptime_conversion(self) -> None:
        result = self._valid(uptime_ms=90_000)
        assert result["uptime_sec"] == 90.0

    def test_battery_voltage_conversion(self) -> None:
        result = self._valid(eps_battery_voltage_mV=3700)
        assert result["eps_battery_voltage_V"] == (3.7)

    def test_obc_temperature_conversion(self) -> None:
        result = self._valid(obc_temperature_cC=2550)
        assert result["obc_temperature_C"] == (25.5)

    def test_battery_temperature_signed_negative(self) -> None:
        # -10 °C → -1000 cC (signed 16-bit)
        result = self._valid(eps_battery_temperature_0_cC=-1000)
        assert result["eps_battery_temperature_0_C"] == (-10.0)

    def test_power_conversion(self) -> None:
        result = self._valid(eps_total_pcu_power_input_cW=1234)
        assert result["eps_total_pcu_power_input_W"] == (12.34)

    def test_eps_enabled_channels_hex_format(self) -> None:
        result = self._valid(eps_enabled_channels_bitfield=0xDEADBEEF)
        assert result["eps_enabled_channels_bitfield"] == "0xDEADBEEF"

    def test_eps_enabled_channels_list(self) -> None:
        result = self._valid(
            eps_enabled_channels_bitfield=(1 << 0) | (1 << 8) | (1 << 13)
        )
        assert json.loads(result["eps_enabled_channels_list"]) == [
            "VBATT_STACK",
            "3V3_GNSS",
            "12V_BOOM",
        ]

    def test_eps_enabled_channels_list_all_stack_collapsed(self) -> None:
        # VBATT_STACK, 5V_STACK, 3V3_STACK all on, plus 5V_MPI and 3V3_GNSS.
        result = self._valid(
            eps_enabled_channels_bitfield=(1 << 0)
            | (1 << 1)
            | (1 << 4)
            | (1 << 5)
            | (1 << 8)
        )
        assert json.loads(result["eps_enabled_channels_list"]) == [
            "5V_MPI",
            "3V3_GNSS",
            "STACK_X3",
        ]

    def test_eps_enabled_channels_list_partial_stack_not_collapsed(self) -> None:
        result = self._valid(eps_enabled_channels_bitfield=(1 << 0) | (1 << 5))
        assert json.loads(result["eps_enabled_channels_list"]) == [
            "VBATT_STACK",
            "3V3_STACK",
        ]

    def test_eps_enabled_channels_list_empty(self) -> None:
        result = self._valid(eps_enabled_channels_bitfield=0)
        assert json.loads(result["eps_enabled_channels_list"]) == []

    def test_eps_enabled_channels_list_invalid_bits(self) -> None:
        result = self._valid(
            eps_enabled_channels_bitfield=(1 << 16) | (1 << 17) | (1 << 31)
        )
        assert json.loads(result["eps_enabled_channels_list"]) == [
            "28V6_CH16_UNUSED",
            "INVALID_CHANNEL(17)",
            "INVALID_CHANNEL(31)",
        ]

    def test_is_fs_mounted_bool(self) -> None:
        assert self._valid(is_fs_mounted=1)["is_fs_mounted"] is True
        assert self._valid(is_fs_mounted=0)["is_fs_mounted"] is False

    def test_gnss_uart_interrupt_enabled_bool(self) -> None:
        assert (
            self._valid(gnss_uart_interrupt_enabled=1)["gnss_uart_interrupt_enabled"]
            is True
        )

    def test_friendly_message_decoded(self) -> None:
        result = self._valid(friendly_message=b"Hello world")
        assert result["friendly_message"] == "Hello world"

    def test_friendly_message_null_terminated(self) -> None:
        # Only the part before the first null byte should appear.
        result = self._valid(friendly_message=b"Hello\x00garbage")
        assert result["friendly_message"] == "Hello"

    def test_enum_fields_resolved(self) -> None:
        result = self._valid(
            active_rf_switch_control_mode=1,
            last_time_sync_source_enum=2,
            eps_mode_enum=1,
            eps_reset_cause_enum=0,
            reboot_reason=4,
            cts1_operation_state=2,
            rbf_pin_state=1,
            mpi_rx_mode_enum=0,
            mpi_transceiver_state_enum=0,
            mpi_last_reason_for_stopping_enum=0,
            gnss_rx_mode_enum=0,
        )
        assert result["active_rf_switch_control_mode"] == "FORCE_ANT1"
        assert result["last_time_sync_source"] == "GNSS_PPS"
        assert result["eps_mode"] == "NOMINAL"
        assert result["eps_reset_cause"] == "POWER_ON"
        assert result["reboot_reason"] == "SOFTWARE_RESET"
        assert result["cts1_operation_state"] == "NOMINAL_WITH_RADIO_TX"
        assert result["rbf_pin_state"] == "FLYING"
        assert result["mpi_rx_mode"] == "COMMAND_MODE"
        assert result["mpi_transceiver_state"] == "INACTIVE"
        assert result["mpi_last_reason_for_stopping"] == "NOT_SET"
        assert result["gnss_rx_mode"] == "COMMAND_MODE"

    def test_utc_time_non_zero(self) -> None:
        # 1_700_000_000_000 ms → a recognisable ISO timestamp
        result = self._valid(unix_epoch_time_ms=1_700_000_000_000)
        assert result["utc_time"] == "2023-11-14T22:13:20.000+00:00"

    def test_utc_time_keeps_milliseconds(self) -> None:
        result = self._valid(unix_epoch_time_ms=1_700_000_000_123)
        assert result["utc_time"] == "2023-11-14T22:13:20.123+00:00"

    def test_utc_time_zero(self) -> None:
        result = self._valid(unix_epoch_time_ms=0)
        assert result["utc_time"] is None

    def test_too_short_raises(self) -> None:
        short = b"\x01" * (BEACON_TOTAL_STRUCT_SIZE - 1)
        with pytest.raises(ValueError, match="Too short"):
            decode_beacon_basic_packet(short)

    def test_wrong_packet_type_raises(self) -> None:
        payload = _make_beacon_payload(packet_type=0x02)
        with pytest.raises(ValueError, match="Unexpected packet_type"):
            decode_beacon_basic_packet(payload)

    def test_total_struct_size_constant(self) -> None:
        # Sanity: our builder should produce exactly BEACON_TOTAL_STRUCT_SIZE bytes.
        assert len(_make_beacon_payload()) == BEACON_TOTAL_STRUCT_SIZE

    def test_extra_bytes_ignored(self) -> None:
        # Extra trailing bytes should not cause an error.
        payload = _make_beacon_payload() + b"\xff" * 10
        result = decode_beacon_basic_packet(payload)
        assert result["packet_type"] == "BEACON_BASIC"

    def test_unknown_enum_values(self) -> None:
        result = self._valid(eps_mode_enum=99)
        assert "UNKNOWN" in result["eps_mode"]


# ---------------------------------------------------------------------------
# Tests for decode_adcs_current_state_1
# ---------------------------------------------------------------------------


def _make_adcs_state_bytes(
    *,
    estim_mode: int = 0,
    control_mode: int = 0,
    run_mode: int = 0,
    asgp4_mode: int = 0,
    bit_indices_set: tuple[int, ...] = (),
) -> bytes:
    """Build a 6-byte ADCS Current State frame from field values + bit offsets."""
    value = estim_mode | (control_mode << 4) | (run_mode << 8) | (asgp4_mode << 10)
    for i in bit_indices_set:
        value |= 1 << i
    return value.to_bytes(6, "little")


class TestDecodeAdcsCurrentState1:
    def test_wrong_length_raises(self) -> None:
        with pytest.raises(ValueError, match="must be 6 bytes"):
            decode_adcs_current_state_1(b"\x00" * 5)

    def test_all_zero_modes(self) -> None:
        result = decode_adcs_current_state_1(_make_adcs_state_bytes())
        assert result["adcs_attitude_estimation_mode"] == "0 - No attitude estimation"
        assert result["adcs_control_mode"] == "0 - No control"
        assert result["adcs_run_mode"] == "0 - Off"
        assert result["adcs_asgp4_mode"] == "0 - Off"

    def test_max_valid_modes(self) -> None:
        result = decode_adcs_current_state_1(
            _make_adcs_state_bytes(
                estim_mode=7, control_mode=15, run_mode=3, asgp4_mode=3
            )
        )
        assert (
            result["adcs_attitude_estimation_mode"] == "7 - User Coded Estimation Mode"
        )
        assert (
            result["adcs_control_mode"]
            == "15 - Target-tracking yaw-only wheel control mode"
        )
        assert result["adcs_run_mode"] == "3 - Simulation"
        assert result["adcs_asgp4_mode"] == "3 - Augment"

    def test_enabled_json_list_single(self) -> None:
        result = decode_adcs_current_state_1(
            _make_adcs_state_bytes(bit_indices_set=(12,))
        )
        assert json.loads(result["adcs_powered_list"]) == ["CUBECONTROL_SIGNAL"]

    def test_enabled_json_list_multiple_preserves_order(self) -> None:
        result = decode_adcs_current_state_1(
            _make_adcs_state_bytes(bit_indices_set=(22, 12, 19))
        )
        assert json.loads(result["adcs_powered_list"]) == [
            "CUBECONTROL_SIGNAL",
            "CUBESTAR",
            "MOTOR_DRIVER",
        ]

    def test_enabled_json_list_empty_by_default(self) -> None:
        result = decode_adcs_current_state_1(_make_adcs_state_bytes())
        assert json.loads(result["adcs_powered_list"]) == []

    def test_sun_above_local_horizon_is_separate_bool(self) -> None:
        result = decode_adcs_current_state_1(
            _make_adcs_state_bytes(bit_indices_set=(23,))
        )
        assert result["adcs_sun_above_local_horizon"] is True
        assert json.loads(result["adcs_powered_list"]) == []

    def test_errors_json_list_single(self) -> None:
        result = decode_adcs_current_state_1(
            _make_adcs_state_bytes(bit_indices_set=(24,))
        )
        assert json.loads(result["adcs_errors"]) == ["CUBESENSE1_COMMS_ERROR"]
        assert json.loads(result["adcs_flags"]) == []

    def test_errors_json_list_multiple_preserves_order(self) -> None:
        result = decode_adcs_current_state_1(
            _make_adcs_state_bytes(bit_indices_set=(46, 24, 32))
        )
        assert json.loads(result["adcs_errors"]) == [
            "CUBESENSE1_COMMS_ERROR",
            "MAGNETOMETER_RANGE_ERROR",
            "STAR_TRACKER_MATCH_ERROR",
        ]

    def test_flags_json_list(self) -> None:
        result = decode_adcs_current_state_1(
            _make_adcs_state_bytes(bit_indices_set=(33, 34, 47))
        )
        assert json.loads(result["adcs_flags"]) == [
            "CAM1_SRAM_OVERCURRENT",
            "CAM1_3V3_OVERCURRENT",
            "STAR_TRACKER_OVERCURRENT",
        ]
        assert json.loads(result["adcs_errors"]) == []

    def test_errors_and_flags_independent_of_enabled_bits(self) -> None:
        # Setting an error/flag bit should not affect unrelated enabled bits.
        result = decode_adcs_current_state_1(
            _make_adcs_state_bytes(bit_indices_set=(24, 33))
        )
        assert json.loads(result["adcs_powered_list"]) == []
        assert json.loads(result["adcs_errors"]) == ["CUBESENSE1_COMMS_ERROR"]
        assert json.loads(result["adcs_flags"]) == ["CAM1_SRAM_OVERCURRENT"]

    def test_no_overlap_between_enabled_error_and_flag_bits(self) -> None:
        enabled_offsets = {i for i, _ in ADCS_ENABLED_BITS}
        error_offsets = {i for i, _ in ADCS_ERROR_BITS}
        flag_offsets = {i for i, _ in ADCS_FLAG_BITS}
        assert enabled_offsets.isdisjoint(error_offsets)
        assert enabled_offsets.isdisjoint(flag_offsets)
        assert error_offsets.isdisjoint(flag_offsets)

    def test_all_36_bit_offsets_accounted_for(self) -> None:
        enabled_offsets = {i for i, _ in ADCS_ENABLED_BITS}
        error_offsets = {i for i, _ in ADCS_ERROR_BITS}
        flag_offsets = {i for i, _ in ADCS_FLAG_BITS}
        sun_above_horizon_offset = {23}
        all_offsets = (
            enabled_offsets | error_offsets | flag_offsets | sun_above_horizon_offset
        )
        assert all_offsets == set(range(12, 48))
        assert len(all_offsets) == 36


# ---------------------------------------------------------------------------
# Tests for decode_beacon_extended_packet
# ---------------------------------------------------------------------------


class TestDecodeBeaconExtended:
    def _valid(self, **kwargs: Any) -> dict[str, Any]:
        return decode_beacon_extended_packet(_make_extended_payload(**kwargs))

    def test_packet_type_label(self) -> None:
        result = self._valid()
        assert result["packet_type"] == "BEACON_EXTENDED"

    def test_shared_fields_still_decoded(self) -> None:
        # Sanity check that the shared basic-beacon fields still come through.
        result = self._valid(satellite_name=b"CTS1", uptime_ms=90_000)
        assert result["satellite_name"] == "CTS1"
        assert result["uptime_sec"] == 90.0

    def test_eps_enabled_channels_list(self) -> None:
        result = self._valid(eps_enabled_channels_bitfield=(1 << 4) | (1 << 12))
        assert json.loads(result["eps_enabled_channels_list"]) == [
            "5V_MPI",
            "12V_MPI",
        ]

    def test_end_version_number(self) -> None:
        result = self._valid(end_version_number=b" X2\x00")
        assert result["end_version_number"] == " X2"

    def test_obc_fields(self) -> None:
        result = self._valid(
            obc_active_oscillator_MHz=16, obc_adc_battery_voltage_mV=7500
        )
        assert result["obc_active_oscillator_MHz"] == 16
        assert result["obc_adc_battery_voltage_V"] == 7.5

    def test_obc_adc_battery_percent(self) -> None:
        # 15.0V OBC reading calibrates to 0.988 * 15.0 + 0.372 = 15.192V, which
        # is (15.192 - 12.4) / (16.0 - 12.4) = 77.56% of the way up the range.
        result = self._valid(obc_adc_battery_voltage_mV=15_000)
        assert result["obc_adc_battery_percent"] == 77.56

    def test_obc_adc_battery_percent_is_none_when_unread(self) -> None:
        result = self._valid(obc_adc_battery_voltage_mV=0)
        assert result["obc_adc_battery_percent"] is None

    def test_mpi_last_temperature_inactive_passthrough(self) -> None:
        result = self._valid(mpi_last_temperature_C=-99)
        assert result["mpi_last_temperature_C"] == -99

    def test_eps_pcu_channel_conversion(self) -> None:
        result = self._valid(
            eps_pcu_ch0_volt_in_mppt_mV=5250,
            eps_pcu_ch0_curr_in_mppt_mA=1200,
            eps_pcu_ch0_curr_ou_mppt_mA=-800,
        )
        assert result["eps_pcu_ch0_volt_in_mppt_V"] == 5.25
        assert result["eps_pcu_ch0_curr_in_mppt_A"] == 1.2
        assert result["eps_pcu_ch0_curr_ou_mppt_A"] == -0.8

    def test_eps_battery_pack_status_bitfield_hex(self) -> None:
        result = self._valid(eps_battery_pack_status_bitfield=0x1234)
        assert result["eps_battery_pack_status_bitfield"] == "0x1234"

    def test_eps_avg_power_conversion(self) -> None:
        result = self._valid(
            eps_total_avg_net_battery_power_cW=-150,
            eps_total_avg_power_distributed_cW=250,
        )
        assert result["eps_total_avg_net_battery_power_W"] == -1.5
        assert result["eps_total_avg_power_distributed_W"] == 2.5

    def test_adcs_current_state_1_decoded_fields_merged_in(self) -> None:
        # bits: estim_mode=1, control_mode=2 -> byte0 = (2<<4)|1 = 0x21
        # run_mode=3, asgp4_mode=0 -> byte1 low nibble = 0x03
        result = self._valid(adcs_current_state_1=bytes([0x21, 0x03, 0, 0, 0, 0]))
        assert result["adcs_attitude_estimation_mode"] == "1 - MEMS rate sensing"
        assert result["adcs_control_mode"] == "2 - Y-Thomson spin"
        assert result["adcs_run_mode"] == "3 - Simulation"
        assert result["adcs_errors"] == "[]"
        assert result["adcs_flags"] == "[]"

    def test_adcs_raw_css_passthrough(self) -> None:
        result = self._valid(adcs_raw_css_1=12, adcs_raw_css_9=99)
        assert result["adcs_raw_css_1"] == 12
        assert result["adcs_raw_css_9"] == 99

    def test_adcs_magnetic_field_conversion(self) -> None:
        result = self._valid(
            adcs_magnetic_field_x_T_en8=1000,
            adcs_magnetic_field_y_T_en8=-500,
            adcs_magnetic_field_z_T_en8=0,
        )
        assert result["adcs_magnetic_field_x_uT"] == 10.0
        assert result["adcs_magnetic_field_y_uT"] == -5.0
        assert result["adcs_magnetic_field_z_uT"] == 0.0

    def test_adcs_angular_rate_norm_conversion(self) -> None:
        result = self._valid(adcs_angular_rate_norm_cdeg_per_sec=250)
        assert result["adcs_angular_rate_norm_deg_per_sec"] == 2.5

    def test_adcs_estimated_rate_conversion(self) -> None:
        result = self._valid(
            adcs_estimated_rate_x_cdeg_per_sec=100,
            adcs_estimated_rate_y_cdeg_per_sec=-100,
            adcs_estimated_rate_z_cdeg_per_sec=0,
        )
        assert result["adcs_estimated_rate_x_deg_per_sec"] == 1.0
        assert result["adcs_estimated_rate_y_deg_per_sec"] == -1.0
        assert result["adcs_estimated_rate_z_deg_per_sec"] == 0.0

    def test_adcs_estimated_angle_conversion(self) -> None:
        result = self._valid(
            adcs_estimated_roll_angle_cdeg=9000,
            adcs_estimated_pitch_angle_cdeg=-4500,
            adcs_estimated_yaw_angle_cdeg=18000,
        )
        assert result["adcs_estimated_roll_angle_deg"] == 90.0
        assert result["adcs_estimated_pitch_angle_deg"] == -45.0
        assert result["adcs_estimated_yaw_angle_deg"] == 180.0

    def test_too_short_raises(self) -> None:
        short = b"\x20" * (BEACON_EXTENDED_TOTAL_STRUCT_SIZE - 1)
        with pytest.raises(ValueError, match="Too short"):
            decode_beacon_extended_packet(short, short)

    def test_wrong_packet_type_raises(self) -> None:
        payload = _make_extended_payload(packet_type=0x01)
        with pytest.raises(ValueError, match="Unexpected packet_type"):
            decode_beacon_extended_packet(payload, payload)

    def test_total_struct_size_constant(self) -> None:
        assert len(_make_extended_payload()) == BEACON_EXTENDED_TOTAL_STRUCT_SIZE

    def test_total_struct_size_is_198(self) -> None:
        # Matches the firmware blob's _Static_assert(sizeof(...) == 198).
        assert BEACON_EXTENDED_TOTAL_STRUCT_SIZE == 198

    def test_extra_bytes_ignored(self) -> None:
        payload = _make_extended_payload() + b"\xff" * 10
        result = decode_beacon_extended_packet(payload, payload)
        assert result["packet_type"] == "BEACON_EXTENDED"

    def test_dispatch_via_decode_packet_safe(self) -> None:
        hex_str = (DUMMY_CSP + _make_extended_payload()).hex()
        result = decode_packet_safe(hex_str)
        assert result is not None
        assert result["packet_type"] == "BEACON_EXTENDED"


# ---------------------------------------------------------------------------
# Tests for decode_beacon_extended_v5plus_packet
# ---------------------------------------------------------------------------


class TestDecodeBeaconExtendedV5Plus:
    def _valid(self, **kwargs: Any) -> dict[str, Any]:
        return decode_beacon_extended_v5plus_packet(_make_v5plus_payload(**kwargs))

    def test_packet_type_label(self) -> None:
        assert self._valid()["packet_type"] == "BEACON_EXTENDED_V5PLUS"

    def test_v5_fields_fill_friendly_message_slot(self) -> None:
        # Matches the firmware's _Static_assert that the v5+ fields exactly
        # replace the 42-byte friendly message.
        assert V5PLUS_FIELDS_SIZE == FRIENDLY_MESSAGE_SIZE

    def test_total_struct_size_is_198(self) -> None:
        assert BEACON_EXTENDED_V5PLUS_TOTAL_STRUCT_SIZE == 198
        assert len(_make_v5plus_payload()) == 198

    def test_end_message_offset_is_126(self) -> None:
        # The firmware asserts end_message stays at its v2-v4 offset of 126.
        payload = _make_v5plus_payload(end_version_number=b" X5\x00")
        assert payload[126:130] == b" X5\x00"

    def test_no_friendly_message(self) -> None:
        assert "friendly_message" not in self._valid()

    def test_shared_and_extended_fields_still_decoded(self) -> None:
        result = self._valid(
            uptime_ms=90_000,
            eps_pcu_ch3_volt_in_mppt_mV=5250,
            adcs_estimated_yaw_angle_cdeg=18000,
        )
        assert result["satellite_name"] == "CTS1"
        assert result["uptime_sec"] == 90.0
        assert result["eps_pcu_ch3_volt_in_mppt_V"] == 5.25
        assert result["adcs_estimated_yaw_angle_deg"] == 180.0

    def test_obc_fields(self) -> None:
        result = self._valid(
            distinct_tcmds_pending=7, duration_since_last_time_sync_sec=65535
        )
        assert result["distinct_tcmds_pending"] == 7
        assert result["duration_since_last_time_sync_sec"] == 65535

    def test_adcs_wheel_speeds(self) -> None:
        result = self._valid(
            adcs_wheel_speed_x_rpm=100,
            adcs_wheel_speed_y_rpm=-2000,
            adcs_wheel_speed_z_rpm=0,
        )
        assert result["adcs_wheel_speed_x_rpm"] == 100
        assert result["adcs_wheel_speed_y_rpm"] == -2000
        assert result["adcs_wheel_speed_z_rpm"] == 0

    def test_adcs_pointing_error_conversion(self) -> None:
        assert (
            self._valid(adcs_pointing_error_cdeg=18000)["adcs_pointing_error_deg"]
            == 180.0
        )

    def test_adcs_innovation_vector_conversion(self) -> None:
        result = self._valid(
            adcs_innovation_vector_x_en4=12345,
            adcs_innovation_vector_y_en4=-1,
            adcs_innovation_vector_z_en4=0,
        )
        assert result["adcs_innovation_vector_x"] == 1.2345
        assert result["adcs_innovation_vector_y"] == -0.0001
        assert result["adcs_innovation_vector_z"] == 0.0

    def test_adcs_gyro_bias_conversion(self) -> None:
        result = self._valid(
            adcs_estimated_gyro_bias_x_mdeg_per_sec=1500,
            adcs_estimated_gyro_bias_y_mdeg_per_sec=-25,
            adcs_estimated_gyro_bias_z_mdeg_per_sec=0,
        )
        assert result["adcs_estimated_gyro_bias_x_deg_per_sec"] == 1.5
        assert result["adcs_estimated_gyro_bias_y_deg_per_sec"] == -0.025
        assert result["adcs_estimated_gyro_bias_z_deg_per_sec"] == 0.0

    def test_power_conversion(self) -> None:
        result = self._valid(
            gnss_power_consumed_cW=255, adcs_total_power_consumed_cW=1234
        )
        assert result["gnss_power_consumed_W"] == 2.55
        assert result["adcs_total_power_consumed_W"] == 12.34

    def test_eps_pcu_ch4_conversion(self) -> None:
        result = self._valid(
            eps_pcu_ch4_volt_in_mppt_mV=5250,
            eps_pcu_ch4_curr_in_mppt_mA=1200,
            eps_pcu_ch4_curr_ou_mppt_mA=-800,
        )
        assert result["eps_pcu_ch4_volt_in_mppt_V"] == 5.25
        assert result["eps_pcu_ch4_curr_in_mppt_A"] == 1.2
        assert result["eps_pcu_ch4_curr_ou_mppt_A"] == -0.8

    def test_bulk_downlink_sha256_prefix(self) -> None:
        path = "mpi/data_2026.bin"
        prefix = hashlib.sha256(path.encode()).digest()[:3]
        result = self._valid(bulk_downlink_file_path_sha256_prefix=prefix)
        assert result["bulk_downlink_file_path_sha256_prefix"] == prefix.hex()

    def test_bulk_downlink_sha256_prefix_none_when_idle(self) -> None:
        result = self._valid(bulk_downlink_file_path_sha256_prefix=b"\x00" * 3)
        assert result["bulk_downlink_file_path_sha256_prefix"] is None

    def test_reserved_not_exposed(self) -> None:
        assert "reserved_v5" not in self._valid()

    @pytest.mark.parametrize(
        ("end_version_number", "expected_str", "expected_stored"),
        [
            (b" X5\x00", " X5", False),
            (b" S5\x00", " S5", True),
        ],
    )
    def test_live_vs_stored_beacon(
        self,
        end_version_number: bytes,
        expected_str: str,
        expected_stored: bool,  # noqa: FBT001
    ) -> None:
        result = self._valid(end_version_number=end_version_number)
        assert result["end_version_number"] == expected_str
        assert result["is_stored_beacon"] is expected_stored

    def test_too_short_raises(self) -> None:
        short = b"\x21" * (BEACON_EXTENDED_V5PLUS_TOTAL_STRUCT_SIZE - 1)
        with pytest.raises(ValueError, match="Too short for BEACON_EXTENDED_V5PLUS"):
            decode_beacon_extended_v5plus_packet(short, short)

    def test_wrong_packet_type_raises(self) -> None:
        payload = _make_v5plus_payload(packet_type=0x20)
        with pytest.raises(ValueError, match="Unexpected packet_type"):
            decode_beacon_extended_v5plus_packet(payload, payload)

    def test_v2_decoder_rejects_v5_packet(self) -> None:
        payload = _make_v5plus_payload()
        with pytest.raises(ValueError, match="Unexpected packet_type"):
            decode_beacon_extended_packet(payload, payload)

    def test_dispatch_via_decode_packet_safe(self) -> None:
        hex_str = (DUMMY_CSP + _make_v5plus_payload(adcs_wheel_speed_y_rpm=-42)).hex()
        result = decode_packet_safe(hex_str)
        assert result is not None
        assert result["packet_type"] == "BEACON_EXTENDED_V5PLUS"
        assert result["adcs_wheel_speed_y_rpm"] == -42

    def test_truncated_packet_is_too_short(self) -> None:
        raw = DUMMY_CSP + _make_v5plus_payload()
        assert not is_packet_too_short(raw)
        assert is_packet_too_short(raw[:-1])


# ---------------------------------------------------------------------------
# Tests for decode_log_message_packet
# ---------------------------------------------------------------------------


class TestDecodeLogMessage:
    def test_basic_message(self) -> None:
        result = decode_log_message_packet(b"\x03Hello, satellite!\n")
        assert result["packet_type"] == "LOG_MESSAGE"
        assert result["log_message"] == "Hello, satellite!"

    def test_no_null_terminator(self) -> None:
        # Should still decode without crashing.
        payload = b"\x03" + b"A" * 10
        result = decode_log_message_packet(payload)
        assert result["log_message"] == "A" * 10

    def test_empty_message(self) -> None:
        result = decode_log_message_packet(b"\x03\n")
        assert result["log_message"] == ""

    def test_too_short_raises(self) -> None:
        with pytest.raises(ValueError, match="Too short"):
            decode_log_message_packet(b"")

    def test_wrong_packet_type_raises(self) -> None:
        with pytest.raises(ValueError, match="Unexpected packet_type"):
            decode_log_message_packet(b"\x01Hello\n")

    def test_utf8_replacement_on_bad_bytes(self) -> None:
        payload = b"\x03\xff\xfe\x00"
        result = decode_log_message_packet(payload)
        # Should not raise; replacement character expected.
        assert isinstance(result["log_message"], str)


# ---------------------------------------------------------------------------
# Tests for decode_tcmd_response_packet
# ---------------------------------------------------------------------------


class TestDecodeTcmdResponse:
    def test_basic_fields(self) -> None:
        payload = _make_tcmd_payload(
            ts_sent=999,
            response_code=0,
            duration_ms=100,
            response_seq_num=1,
            response_max_seq_num=3,
            data=b"result\x00",
        )
        result = decode_tcmd_response_packet(payload)
        assert result["packet_type"] == "TCMD_RESPONSE"
        assert result["tcmd_ts_sent"] == 999
        assert result["tcmd_response_code"] == 0
        assert result["tcmd_duration_ms"] == 100
        assert result["tcmd_response_seq_num"] == 1
        assert result["tcmd_response_max_seq_num"] == 3
        assert result["tcmd_response_text"] == "result"

    def test_non_zero_response_code(self) -> None:
        payload = _make_tcmd_payload(response_code=42)
        result = decode_tcmd_response_packet(payload)
        assert result["tcmd_response_code"] == 42

    def test_empty_data(self) -> None:
        payload = _make_tcmd_payload(data=b"")
        result = decode_tcmd_response_packet(payload)
        assert result["tcmd_response_text"] == ""

    def test_data_without_null(self) -> None:
        payload = _make_tcmd_payload(data=b"ABCDE")
        result = decode_tcmd_response_packet(payload)
        assert result["tcmd_response_text"] == "ABCDE"

    def test_too_short_raises(self) -> None:
        with pytest.raises(ValueError, match="Too short"):
            decode_tcmd_response_packet(b"\x04\x00")

    def test_wrong_packet_type_raises(self) -> None:
        payload = _make_tcmd_payload(packet_type=0x01)
        with pytest.raises(ValueError, match="Unexpected packet_type"):
            decode_tcmd_response_packet(payload)

    def test_multipart_sequence(self) -> None:
        p0 = _make_tcmd_payload(
            response_seq_num=0, response_max_seq_num=2, data=b"part0"
        )
        p1 = _make_tcmd_payload(
            response_seq_num=1, response_max_seq_num=2, data=b"part1"
        )
        r0 = decode_tcmd_response_packet(p0)
        r1 = decode_tcmd_response_packet(p1)
        assert r0["tcmd_response_seq_num"] == 0
        assert r1["tcmd_response_seq_num"] == 1
        assert r0["tcmd_response_max_seq_num"] == 2


# ---------------------------------------------------------------------------
# Tests for decode_bulk_file_downlink_packet
# ---------------------------------------------------------------------------


class TestDecodeBulkFileDownlink:
    def test_basic_fields(self) -> None:
        payload = _make_bulk_payload(file_offset=256, data=b"\x01\x02\x03\x04")
        result = decode_bulk_file_downlink_packet(payload, payload)
        assert result["packet_type"] == "BULK_FILE_DOWNLINK"
        assert result["bulk_file_offset"] == 256
        assert result["bulk_data_len"] == 4
        assert result["bulk_data_hex"] == "01020304"

    def test_zero_offset(self) -> None:
        payload = _make_bulk_payload(file_offset=0)
        result = decode_bulk_file_downlink_packet(payload, payload)
        assert result["bulk_file_offset"] == 0

    def test_large_offset(self) -> None:
        payload = _make_bulk_payload(file_offset=0xFFFFFFFF)
        result = decode_bulk_file_downlink_packet(payload, payload)
        assert result["bulk_file_offset"] == 0xFFFFFFFF

    def test_empty_data(self) -> None:
        payload = _make_bulk_payload(data=b"")
        result = decode_bulk_file_downlink_packet(payload, payload)
        assert result["bulk_data_len"] == 0
        assert result["bulk_data_hex"] == ""

    def test_trailing_junk_past_max_data_dropped(self) -> None:
        data = bytes(range(195))
        payload = _make_bulk_payload(data=data + b"\xe0\x02")
        result = decode_bulk_file_downlink_packet(payload, payload, crc_valid=False)
        assert result["bulk_data_len"] == 195
        assert result["bulk_data_hex"] == data.hex()

    def test_too_short_raises(self) -> None:
        with pytest.raises(ValueError, match="Too short"):
            decode_bulk_file_downlink_packet(b"\x10", b"\x10")

    def test_wrong_packet_type_raises(self) -> None:
        payload = _make_bulk_payload(packet_type=0x01)
        with pytest.raises(ValueError, match="Unexpected packet_type"):
            decode_bulk_file_downlink_packet(payload, payload)


# ---------------------------------------------------------------------------
# Tests for decode_packet_safe (top-level dispatcher)
# ---------------------------------------------------------------------------


class TestDecodePacketSafe:
    def _wrap(self, payload: bytes) -> str:
        """Wrap payload with a dummy CSP header and hex-encode."""
        return (DUMMY_CSP + payload).hex()

    def test_beacon_basic_dispatch(self) -> None:
        hex_str = self._wrap(_make_beacon_payload())
        result = decode_packet_safe(hex_str)
        assert result is not None
        assert result["packet_type"] == "BEACON_BASIC"
        assert result["csp_header_hex"] == DUMMY_CSP.hex()

    def test_log_message_dispatch(self) -> None:
        hex_str = self._wrap(_make_log_payload(message=b"test log\n"))
        result = decode_packet_safe(hex_str)
        assert result is not None
        assert result["packet_type"] == "LOG_MESSAGE"
        assert result["log_message"] == "test log"

    def test_tcmd_response_dispatch(self) -> None:
        hex_str = self._wrap(_make_tcmd_payload(data=b"ok\n"))
        result = decode_packet_safe(hex_str)
        assert result is not None
        assert result["packet_type"] == "TCMD_RESPONSE"

    def test_bulk_file_downlink_dispatch(self) -> None:
        hex_str = self._wrap(_make_bulk_payload())
        result = decode_packet_safe(hex_str)
        assert result is not None
        assert result["packet_type"] == "BULK_FILE_DOWNLINK"

    def test_invalid_hex_returns_none(self) -> None:
        result = decode_packet_safe("ZZZZZZZZ")
        assert result is None

    def test_too_short_returns_none(self) -> None:
        # Only 4 bytes → stripped CSP leaves 0 payload bytes.
        result = decode_packet_safe(DUMMY_CSP.hex())
        assert result is None

    def test_unknown_packet_type_returns_unknown(self) -> None:
        # Packet type byte 0xFF is not in PACKET_TYPE_MAP.
        hex_str = self._wrap(b"\xff" + b"\x00" * 10)
        result = decode_packet_safe(hex_str)
        assert result is not None
        assert result["packet_type"] == "UNKNOWN"

    def test_csp_header_always_present(self) -> None:
        hex_str = self._wrap(_make_beacon_payload())
        result = decode_packet_safe(hex_str)
        assert isinstance(result, dict)
        assert "csp_header_hex" in result

    def test_malformed_beacon_falls_back_gracefully(self) -> None:
        # Valid type byte but truncated body → decoder raises, safe wrapper
        # should return a partial result with the type name, not raise.
        bad_beacon = b"\x01" + b"\x00" * 5  # way too short
        hex_str = self._wrap(bad_beacon)
        result = decode_packet_safe(hex_str)
        assert result is not None
        assert "BEACON_BASIC" in result.get("packet_type", "")

    def test_empty_string_returns_none(self) -> None:
        result = decode_packet_safe("")
        assert result is None


# ---------------------------------------------------------------------------
# Tests for PACKET_TYPE_MAP consistency
# ---------------------------------------------------------------------------


class TestPacketTypeMaps:
    def test_inv_map_is_inverse(self) -> None:
        for k, v in PACKET_TYPE_MAP.items():
            assert PACKET_TYPE_MAP_INV[v] == k

    def test_all_expected_types_present(self) -> None:
        for name in (
            "BEACON_BASIC",
            "LOG_MESSAGE",
            "TCMD_RESPONSE",
            "BULK_FILE_DOWNLINK",
            "BEACON_EXTENDED",
            "BEACON_EXTENDED_V5PLUS",
            "GNSS_BESTXYZB_SAMPLE",
        ):
            assert name in PACKET_TYPE_MAP_INV


# ---------------------------------------------------------------------------
# Tests for struct size constants
# ---------------------------------------------------------------------------


class TestSizeConstants:
    def test_beacon_fixed_size_matches_format(self) -> None:
        assert struct.calcsize(FIXED_FMT) == BEACON_FIXED_SIZE

    def test_beacon_total_size(self) -> None:
        assert (
            BEACON_TOTAL_STRUCT_SIZE
            == BEACON_FIXED_SIZE + FRIENDLY_MESSAGE_SIZE + END_MESSAGE_SIZE
        )

    def test_tcmd_header_size_matches_format(self) -> None:
        assert struct.calcsize(TCMD_RESPONSE_HEADER_FMT) == TCMD_RESPONSE_HEADER_SIZE

    def test_bulk_header_size_matches_format(self) -> None:
        assert struct.calcsize(BULK_DOWNLINK_HEADER_FMT) == BULK_DOWNLINK_HEADER_SIZE

    def test_csp_header_size(self) -> None:
        assert CSP_HEADER_SIZE == 4

    def test_novatel_header_size(self) -> None:
        assert NOVATEL_HEADER_SIZE == 28

    def test_bestxyz_body_size(self) -> None:
        assert BESTXYZ_BODY_SIZE == 112


# ---------------------------------------------------------------------------
# Tests for convert_obc_adc_battery_voltage_to_percent
# ---------------------------------------------------------------------------


class TestConvertObcAdcBatteryVoltageToPercent:
    def test_min_voltage_is_zero_percent(self) -> None:
        # The OBC reading which calibrates exactly onto the 12.4V minimum.
        obc_volts = (12.4 - 0.372) / 0.988
        assert convert_obc_adc_battery_voltage_to_percent(obc_volts) == 0.0

    def test_max_voltage_is_one_hundred_percent(self) -> None:
        obc_volts = (16.0 - 0.372) / 0.988
        assert convert_obc_adc_battery_voltage_to_percent(obc_volts) == 100.0

    def test_midpoint(self) -> None:
        obc_volts = (14.2 - 0.372) / 0.988
        assert convert_obc_adc_battery_voltage_to_percent(obc_volts) == 50.0

    def test_above_max_exceeds_one_hundred_percent(self) -> None:
        percent = convert_obc_adc_battery_voltage_to_percent(17.0)
        assert percent is not None
        assert percent > 100.0

    def test_below_min_is_negative(self) -> None:
        percent = convert_obc_adc_battery_voltage_to_percent(11.0)
        assert percent is not None
        assert percent < 0.0

    @pytest.mark.parametrize("voltage_volts", [0.0, -1.5])
    def test_non_positive_reading_is_none(self, voltage_volts: float) -> None:
        assert convert_obc_adc_battery_voltage_to_percent(voltage_volts) is None


# ---------------------------------------------------------------------------
# Tests for decode_gnss_bestxyzb_sample_packet
# ---------------------------------------------------------------------------


def _novatel_crc32_reference(data: bytes) -> int:
    """Direct port of `CalculateBlockCRC32` from the NovAtel OEM7 manual."""
    crc = 0
    for byte in data:
        value = (crc ^ byte) & 0xFF
        for _ in range(8):
            value = (value >> 1) ^ 0xEDB88320 if value & 1 else value >> 1
        crc = ((crc >> 8) & 0x00FFFFFF) ^ value
    return crc


def _make_bestxyzb(  # noqa: PLR0913
    *,
    message_id: int = 241,
    time_status: int = 180,  # FINESTEERING
    gps_week: int = 2400,
    gps_week_ms: int = 345_600_000,
    receiver_status: int = 0,
    p_sol_status: int = 0,  # SOL_COMPUTED
    pos_type: int = 16,  # SINGLE
    position_m: tuple[float, float, float] = (1_000_000.0, -4_000_000.0, 5_500_000.0),
    velocity_m_per_s: tuple[float, float, float] = (3.0, 4.0, 0.0),
    ext_sol_stat: int = 0x06,  # Iono: multi-frequency computed.
    galileo_beidou_sig_mask: int = 0x00,
    gps_glonass_sig_mask: int = 0x11,  # GPS L1 + GLONASS L1.
    sol_age_sec: float = 0.0,
    include_crc: bool = True,
) -> bytes:
    body = struct.pack(
        BESTXYZ_BODY_FMT,
        p_sol_status,
        pos_type,
        *position_m,
        1.5,
        2.5,
        3.5,
        0,  # v_sol_status: SOL_COMPUTED
        8,  # vel_type: DOPPLER_VELOCITY
        *velocity_m_per_s,
        0.25,
        0.5,
        0.75,
        b"0\x00\x00\x00",
        0.15,
        0.0,
        sol_age_sec,
        12,
        9,
        9,
        0,
        0,
        ext_sol_stat,
        galileo_beidou_sig_mask,
        gps_glonass_sig_mask,
    )
    header = struct.pack(
        NOVATEL_HEADER_FMT,
        b"\xaa\x44\x12",
        NOVATEL_HEADER_SIZE,
        message_id,
        0x00,
        0x20,
        len(body),
        0,
        100,  # idle_time -> 50%
        time_status,
        gps_week,
        gps_week_ms,
        receiver_status,
        0,
        16_809,
    )
    raw = header + body
    if include_crc:
        raw += struct.pack("<I", _novatel_crc32_reference(raw))
    return raw


def _make_gnss_payload(
    *,
    downlink_seq_num: int = 513,
    ring_position: int = 7,
    bestxyzb: bytes | None = None,
) -> bytes:
    if bestxyzb is None:
        bestxyzb = _make_bestxyzb()
    return (
        struct.pack(GNSS_DOWNLINK_HEADER_FMT, 0x30, downlink_seq_num, ring_position)
        + bestxyzb
    )


class TestNovatelCrc32:
    @pytest.mark.parametrize("data", [b"", b"\x00", b"123456789", bytes(range(256))])
    def test_matches_reference_implementation(self, data: bytes) -> None:
        assert novatel_crc32(data) == _novatel_crc32_reference(data)


class TestEcefToGeodetic:
    def test_equator_prime_meridian(self) -> None:
        lat, lon, height = ecef_to_geodetic(6_378_137.0, 0.0, 0.0)
        assert abs(lat - 0.0) < 1e-9
        assert abs(lon - 0.0) < 1e-9
        assert abs(height - 0.0) < 1e-6

    def test_north_pole_leo(self) -> None:
        lat, _lon, height = ecef_to_geodetic(0.0, 0.0, 6_356_752.314245 + 500_000.0)
        assert abs(lat - 90.0) < 1e-9
        assert abs(height - 500_000.0) < 1e-3


class TestDecodeGnssBestxyzbSample:
    def test_decodes_packet_fields(self) -> None:
        result = decode_gnss_bestxyzb_sample_packet(_make_gnss_payload())
        assert result["packet_type"] == "GNSS_BESTXYZB_SAMPLE"
        assert result["gnss_downlink_seq_num"] == 513
        assert result["gnss_ring_position"] == 7

    def test_all_keys_prefixed(self) -> None:
        result = decode_gnss_bestxyzb_sample_packet(_make_gnss_payload())
        assert all(k.startswith("gnss_") for k in result if k != "packet_type")

    def test_header_fields(self) -> None:
        result = decode_gnss_bestxyzb_sample_packet(_make_gnss_payload())
        assert result["gnss_crc_valid"] is True
        assert json.loads(result["gnss_misc_json"])["message_id"] == 241
        assert result["gnss_idle_time_percent"] == 50.0
        assert result["gnss_time_status"] == "FINESTEERING"
        assert result["gnss_gps_week"] == 2400
        assert result["gnss_gps_week_ms"] == 345_600_000
        assert json.loads(result["gnss_misc_json"])["receiver_sw_version"] == 16_809

    def test_solution_utc_time(self) -> None:
        # GPS week 2400 starts 2026-01-04T00:00:00 GPS; +4 days, -18 leap seconds.
        result = decode_gnss_bestxyzb_sample_packet(_make_gnss_payload())
        assert result["gnss_solution_utc_time"] == "2026-01-07T23:59:42.000+00:00"

    def test_solution_utc_time_subtracts_solution_age(self) -> None:
        bestxyzb = _make_bestxyzb(sol_age_sec=90.5)
        result = decode_gnss_bestxyzb_sample_packet(
            _make_gnss_payload(bestxyzb=bestxyzb)
        )
        assert result["gnss_solution_age_sec"] == 90.5
        assert result["gnss_solution_utc_time"] == "2026-01-07T23:58:11.500+00:00"

    def test_solution_utc_time_none_when_time_unknown(self) -> None:
        payload = _make_gnss_payload(bestxyzb=_make_bestxyzb(time_status=20))
        result = decode_gnss_bestxyzb_sample_packet(payload)
        assert result["gnss_time_status"] == "UNKNOWN"
        assert result["gnss_solution_utc_time"] is None

    def test_position_velocity(self) -> None:
        result = decode_gnss_bestxyzb_sample_packet(_make_gnss_payload())
        assert result["gnss_position_solution_status"] == "SOL_COMPUTED"
        assert result["gnss_position_type"] == "SINGLE"
        assert result["gnss_position_x_m"] == 1_000_000.0
        assert result["gnss_position_y_m"] == -4_000_000.0
        assert result["gnss_position_z_m"] == 5_500_000.0
        assert result["gnss_position_z_stddev_m"] == 3.5
        assert result["gnss_velocity_type"] == "DOPPLER_VELOCITY"
        assert result["gnss_velocity_x_m_per_s"] == 3.0
        assert result["gnss_velocity_z_stddev_m_per_s"] == 0.75
        assert result["gnss_ecef_speed_m_per_s"] == 5.0
        assert json.loads(result["gnss_misc_json"])["base_station_id"] == "0"
        assert result["gnss_num_svs_tracked"] == 12
        assert result["gnss_num_svs_in_solution"] == 9

    def test_geodetic_derived(self) -> None:
        # 500 km above Calgary, converted to ECEF with the WGS84 forward formula.
        lat, lon, height_m = math.radians(51.05), math.radians(-114.07), 500_000.0
        e2 = 0.0066943799901413165
        n = 6_378_137.0 / math.sqrt(1 - e2 * math.sin(lat) ** 2)
        position_m = (
            (n + height_m) * math.cos(lat) * math.cos(lon),
            (n + height_m) * math.cos(lat) * math.sin(lon),
            (n * (1 - e2) + height_m) * math.sin(lat),
        )
        bestxyzb = _make_bestxyzb(position_m=position_m)
        result = decode_gnss_bestxyzb_sample_packet(
            _make_gnss_payload(bestxyzb=bestxyzb)
        )
        assert abs(result["gnss_latitude_deg"] - 51.05) < 1e-6
        assert abs(result["gnss_longitude_deg"] + 114.07) < 1e-6
        assert abs(result["gnss_height_above_ellipsoid_km"] - 500.0) < 1e-3

    def test_zero_position_has_no_geodetic(self) -> None:
        bestxyzb = _make_bestxyzb(
            pos_type=0, p_sol_status=1, position_m=(0.0, 0.0, 0.0)
        )
        result = decode_gnss_bestxyzb_sample_packet(
            _make_gnss_payload(bestxyzb=bestxyzb)
        )
        assert result["gnss_position_solution_status"] == "INSUFFICIENT_OBS"
        assert result["gnss_position_type"] == "NONE"
        assert result["gnss_latitude_deg"] is None
        assert result["gnss_height_above_ellipsoid_km"] is None

    def test_bitfields(self) -> None:
        bestxyzb = _make_bestxyzb(
            receiver_status=(1 << 19) | (1 << 5) | (0b01 << 25),
            ext_sol_stat=0x06 | 0x20,
            galileo_beidou_sig_mask=0x11,
        )
        result = decode_gnss_bestxyzb_sample_packet(
            _make_gnss_payload(bestxyzb=bestxyzb)
        )
        misc = json.loads(result["gnss_misc_json"])
        assert misc["receiver_status_bitfield"] == "0x02080020"
        assert json.loads(result["gnss_receiver_status_flags"]) == [
            "ANTENNA_OPEN_CIRCUIT",
            "POSITION_SOLUTION_INVALID",
        ]
        assert misc["receiver_status_version"] == 1
        assert result["gnss_pseudorange_iono_correction"] == "MULTI_FREQUENCY_COMPUTED"
        assert misc["extended_solution_flags"] == ["ANTENNA_INFO_MISSING"]
        assert json.loads(result["gnss_galileo_beidou_signals_used"]) == [
            "GALILEO_E1",
            "BEIDOU_B1",
        ]
        assert json.loads(result["gnss_gps_glonass_signals_used"]) == [
            "GPS_L1",
            "GLONASS_L1",
        ]

    def test_geodetic_for_less_reliable_single_fix(self) -> None:
        # A held SINGLE fix with INSUFFICIENT_OBS is still a real position.
        bestxyzb = _make_bestxyzb(p_sol_status=1, pos_type=16, sol_age_sec=30.0)
        result = decode_gnss_bestxyzb_sample_packet(
            _make_gnss_payload(bestxyzb=bestxyzb)
        )
        assert result["gnss_position_solution_status"] == "INSUFFICIENT_OBS"
        assert result["gnss_latitude_deg"] is not None
        assert result["gnss_longitude_deg"] is not None
        assert result["gnss_height_above_ellipsoid_km"] is not None

    def test_no_geodetic_for_placeholder_position(self) -> None:
        # Flight data: with no valid fix, the receiver reports a placeholder
        # position ~107,800 km up, even with a SINGLE position type. It must
        # not show up as a real latitude/longitude.
        bestxyzb = _make_bestxyzb(
            p_sol_status=3,
            pos_type=16,
            position_m=(9_776_259.66, 7_266_699.807, 113_507_980.881),
        )
        result = decode_gnss_bestxyzb_sample_packet(
            _make_gnss_payload(bestxyzb=bestxyzb)
        )
        assert result["gnss_position_solution_status"] == "SINGULARITY"
        assert result["gnss_position_z_m"] == 113_507_980.881
        assert result["gnss_latitude_deg"] is None
        assert result["gnss_longitude_deg"] is None
        assert result["gnss_height_above_ellipsoid_km"] is None

    def test_misc_json_keys(self) -> None:
        result = decode_gnss_bestxyzb_sample_packet(_make_gnss_payload())
        misc = json.loads(result["gnss_misc_json"])
        assert set(misc) == {
            "message_id",
            "message_type",
            "port_address",
            "message_length",
            "sequence",
            "receiver_status_bitfield",
            "receiver_status_version",
            "receiver_sw_version",
            "velocity_latency_sec",
            "base_station_id",
            "differential_age_sec",
            "num_svs_l1_in_solution",
            "extended_solution_status",
            "extended_solution_flags",
        }
        # None of the packed fields also appear as their own column.
        assert not any(f"gnss_{k}" in result for k in misc)

    def test_without_crc(self) -> None:
        payload = _make_gnss_payload(bestxyzb=_make_bestxyzb(include_crc=False))
        result = decode_gnss_bestxyzb_sample_packet(payload)
        assert result["gnss_crc_valid"] is None
        assert result["gnss_position_x_m"] == 1_000_000.0

    def test_bad_crc(self) -> None:
        bestxyzb = bytearray(_make_bestxyzb())
        bestxyzb[-1] ^= 0xFF
        result = decode_gnss_bestxyzb_sample_packet(
            _make_gnss_payload(bestxyzb=bytes(bestxyzb))
        )
        assert result["gnss_crc_valid"] is False

    def test_bad_sync_raises(self) -> None:
        bestxyzb = b"\x00" + _make_bestxyzb()[1:]
        with pytest.raises(ValueError, match="sync"):
            decode_gnss_bestxyzb_sample_packet(_make_gnss_payload(bestxyzb=bestxyzb))

    def test_wrong_message_id_raises(self) -> None:
        bestxyzb = _make_bestxyzb(message_id=42)
        with pytest.raises(ValueError, match="message ID 42"):
            decode_gnss_bestxyzb_sample_packet(_make_gnss_payload(bestxyzb=bestxyzb))

    def test_truncated_raises(self) -> None:
        with pytest.raises(ValueError, match="Too short"):
            decode_gnss_bestxyzb_sample_packet(_make_gnss_payload()[:100])

    def test_via_decode_packet_safe(self) -> None:
        result = decode_packet_safe((DUMMY_CSP + _make_gnss_payload()).hex())
        assert result is not None
        assert result["packet_type"] == "GNSS_BESTXYZB_SAMPLE"
        assert result["gnss_position_type"] == "SINGLE"


# ---------------------------------------------------------------------------
# Tests for is_packet_too_short (pre-filter for decode_to_df)
# ---------------------------------------------------------------------------


class TestIsPacketTooShort:
    @pytest.mark.parametrize("packet_type", sorted(_PACKET_MIN_PAYLOAD_SIZES))
    def test_agrees_with_decoder(self, packet_type: int) -> None:
        """One byte under the minimum is too short (and the decoder agrees);
        exactly the minimum isn't.
        """
        min_size = _PACKET_MIN_PAYLOAD_SIZES[packet_type]
        exact = bytes([packet_type]) + b"\x00" * (min_size - 1)
        assert not is_packet_too_short(DUMMY_CSP + exact)
        short = exact[:-1]
        if short:  # Can't be shorter than the packet_type byte itself.
            assert is_packet_too_short(DUMMY_CSP + short)
            with pytest.raises(ValueError):  # noqa: PT011
                _PACKET_DECODERS[packet_type](short, DUMMY_CSP + short)

    def test_unknown_type_and_header_only(self) -> None:
        assert not is_packet_too_short(DUMMY_CSP + b"\xff")
        assert not is_packet_too_short(DUMMY_CSP)


# ---------------------------------------------------------------------------
# Tests for decode_to_df (vectorized hex parsing + CRC check)
# ---------------------------------------------------------------------------


def _with_crc(packet: bytes) -> bytes:
    return packet + crc32c(packet).to_bytes(4, "big")


class TestDecodeToDf:
    def _decode(self, hex_payloads: list[str]) -> pl.DataFrame:
        df = pl.DataFrame(
            {"hex_payload": hex_payloads}, schema={"hex_payload": pl.String}
        )
        return decode_to_df(df, sort_setting="no_sort")

    def test_bulk_trailing_crc_is_trimmed(self) -> None:
        packet = _with_crc(DUMMY_CSP + _make_bulk_payload(data=b"\x01\x02\x03"))
        row = self._decode([packet.hex()]).row(0, named=True)
        assert row["csp_crc_valid"] is True
        assert row["bulk_data_hex"] == "010203"

    def test_bulk_without_crc_keeps_all_data(self) -> None:
        packet = DUMMY_CSP + _make_bulk_payload(data=b"\x01\x02\x03\x04\x05")
        row = self._decode([packet.hex()]).row(0, named=True)
        assert row["csp_crc_valid"] is False
        assert row["bulk_data_hex"] == "0102030405"

    def test_matches_decode_packet_safe(self) -> None:
        """The vectorized path agrees with the one-packet-at-a-time one,
        including for payloads that don't decode at all.
        """
        hex_payloads = [
            _with_crc(DUMMY_CSP + _make_beacon_payload()).hex(),
            (DUMMY_CSP + _make_beacon_payload()).hex(),  # no CRC
            _with_crc(DUMMY_CSP + _make_log_payload(message=b"hi\n")).hex().upper(),
            _with_crc(DUMMY_CSP + _make_tcmd_payload(data=b"ok\n")).hex(),
            _with_crc(DUMMY_CSP + b"\xff" + b"\x00" * 10).hex(),  # unknown type
            DUMMY_CSP.hex(),  # too short
            "ZZZZZZZZ",  # invalid hex
            "",
        ]
        result = self._decode(hex_payloads)

        assert result["hex_payload"].to_list() == hex_payloads
        for row in result.iter_rows(named=True):
            expected = decode_packet_safe(row["hex_payload"]) or {}
            decoded_cols = {
                k for k in row if k not in ("hex_payload", "general_message")
            }
            assert {k: row[k] for k in expected} == expected
            assert all(row[k] is None for k in decoded_cols - expected.keys())

    def test_too_short_packet_is_skipped(self) -> None:
        """A truncated packet keeps its row, but with nothing decoded."""
        truncated = (DUMMY_CSP + _make_beacon_payload()[:50]).hex()
        valid = (DUMMY_CSP + _make_beacon_payload()).hex()
        result = self._decode([truncated, valid])
        assert result["hex_payload"].to_list() == [truncated, valid]
        assert result["packet_type"].to_list() == [None, "BEACON_BASIC"]
