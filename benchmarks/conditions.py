"""What can disturb a measurement on this Mac, and how much memory a process uses. Read without administrator rights."""
from __future__ import annotations

import ctypes
import os
import re
import sys
from typing import NamedTuple

from gpt_inference.machine import output, thermal_state

LOWEST_PERFORMANCE_SHARE = 0.90
HIGHEST_THERMAL_STATE = 1  # macOS: 0 nominal, 1 fair, 2 serious, 3 critical


class Conditions(NamedTuple):
    mains: bool | None
    low_power: bool | None
    thermal: int | None
    performance_share: float | None  # of this process's CPU time in the timed part


def problems(c: Conditions, device: str) -> list[str]:
    """Why a measurement has to be repeated: the reasons of docs/protocol.md. The measured time is not one."""
    found = []
    if not c.mains:
        found.append("not on mains power")
    if c.thermal > HIGHEST_THERMAL_STATE:
        found.append(f"thermal state {c.thermal}")
    if device == "cpu" and c.performance_share < LOWEST_PERFORMANCE_SHARE:
        found.append(f"{c.performance_share:.2%} of the CPU time on performance cores")
    return found


def no_rule_for(c: Conditions) -> str | None:
    """Cases for which the protocol has no rule. The benchmark stops there and does not decide by itself."""
    if None in c:
        return f"stopped: the conditions could not be read: {c._asdict()}"
    return "stopped: low-power mode is on" if c.low_power else None


class _Usage(ctypes.Structure):
    """``struct rusage_info_v6`` of macOS, up to its end; every field is 64 bits wide after the id."""

    _names = (
        "user_time system_time pkg_idle_wkups interrupt_wkups pageins wired_size resident_size phys_footprint "
        "proc_start_abstime proc_exit_abstime child_user_time child_system_time child_pkg_idle_wkups "
        "child_interrupt_wkups child_pageins child_elapsed_abstime diskio_bytesread diskio_byteswritten "
        "cpu_time_qos_default cpu_time_qos_maintenance cpu_time_qos_background cpu_time_qos_utility "
        "cpu_time_qos_legacy cpu_time_qos_user_initiated cpu_time_qos_user_interactive billed_system_time "
        "serviced_system_time logical_writes lifetime_max_phys_footprint instructions cycles billed_energy "
        "serviced_energy interval_max_phys_footprint runnable_time flags user_ptime system_ptime pinstructions "
        "pcycles energy_nj penergy_nj secure_time_in_system secure_ptime_in_system neural_footprint "
        "lifetime_max_neural_footprint interval_max_neural_footprint"
    ).split()
    _fields_ = [("uuid", ctypes.c_uint8 * 16), *((name, ctypes.c_uint64) for name in _names), ("reserved", ctypes.c_uint64 * 9)]


def _library():
    return ctypes.CDLL("/usr/lib/libproc.dylib")


def _usage() -> _Usage:
    usage = _Usage()
    if _library().proc_pid_rusage(os.getpid(), 6, ctypes.byref(usage)):
        raise OSError("macOS did not report the resources of this process")
    return usage


class _HeapStatistics(ctypes.Structure):
    """``malloc_statistics_t`` of macOS."""

    _fields_ = [("blocks_in_use", ctypes.c_uint), ("size_in_use", ctypes.c_size_t), ("max_size_in_use", ctypes.c_size_t), ("size_allocated", ctypes.c_size_t)]


def bytes_in_use() -> int:
    """All blocks that this process holds from the memory allocator of macOS, without the free ones that the allocator keeps."""
    found = _HeapStatistics()
    ctypes.CDLL(None).malloc_zone_statistics(None, ctypes.byref(found))
    return found.size_in_use


def footprint_mb() -> dict[str, float]:
    """The memory that macOS charges to this process ("Memory" in Activity Monitor): now, and the highest value since ``reset_peak``."""
    usage = _usage()
    return {"now": usage.phys_footprint / 2**20, "peak": usage.interval_max_phys_footprint / 2**20}


def reset_peak() -> None:
    if _library().proc_reset_footprint_interval(os.getpid()):
        raise OSError("macOS did not reset the peak")


def cpu_times() -> tuple[int, int]:
    """CPU time of this process so far: on all cores, and on performance cores."""
    if sys.platform != "darwin":
        return 0, 0
    usage = _usage()
    return usage.user_time + usage.system_time, usage.user_ptime + usage.system_ptime


def share(spent: tuple[int, int]) -> float | None:
    """Performance cores' share of the CPU time that was spent between two calls of ``cpu_times``."""
    return round(spent[1] / spent[0], 4) if spent[0] else None


def read_conditions(performance_share: float | None = None) -> Conditions:
    """The state of the Mac right now, together with the share that was measured before."""
    if sys.platform != "darwin":
        return Conditions(None, None, None, performance_share)
    battery, power = output("pmset", "-g", "batt"), output("pmset", "-g")
    low = re.search(r"lowpowermode\s+(\d)", power)
    return Conditions(
        mains="'AC Power'" in battery if battery else None, low_power=low.group(1) == "1" if low else None, thermal=thermal_state(), performance_share=performance_share)
