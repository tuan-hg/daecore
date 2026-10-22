"""This machine's time zone, as the UTC offset in force at each instant.

Windows reads its dynamic time-zone information, which keeps every year's
rules, and converts forward with ``SystemTimeToTzSpecificLocalTimeEx``; Linux
and macOS load a ``zoneinfo`` zone from ``TZ`` or the system zone file. When
the zone cannot be read, the C runtime's local time is the best effort, though
it applies today's daylight-saving rules to past years. Conversion only runs
forward, from UTC: the inverse refuses early years and cannot name a repeated
or skipped hour.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, tzinfo

from daecore import exception_text

logger = logging.getLogger(__name__)

# Python's representable instants less a day at each end, so every local time stays representable.
_FIRST = datetime(1, 1, 2, tzinfo=UTC)
_LAST = datetime(9999, 12, 30, 23, 59, 59, 999999, tzinfo=UTC)


@dataclass(frozen=True)
class Zone:
    """A zone as ``offset``: local time minus UTC at a UTC instant from ``first`` through ``last``.

    Outside that range the source cannot convert; inside it, a failure is an error.
    """

    name: str
    offset: Callable[[datetime], timedelta]
    first: datetime
    last: datetime


def tzinfo_zone(zone: tzinfo, name: str | None = None) -> Zone:
    """A ``tzinfo`` zone, such as a ``ZoneInfo``."""
    return Zone(name or str(zone), lambda instant: instant.astimezone(zone).utcoffset(), _FIRST, _LAST)


def c_runtime_zone() -> Zone:
    """The C runtime's local time, as ``datetime.astimezone`` applies it."""
    # Windows' C runtime converts only 1970 through 3000.
    return Zone('C runtime', lambda instant: instant.astimezone().utcoffset(),
                datetime(1970, 1, 2, tzinfo=UTC), datetime(3000, 12, 30, 23, 59, 59, 999999, tzinfo=UTC))


def windows_zone(key: str | None = None) -> Zone:
    """This machine's Windows zone, or the one ``key`` names, with every year's rules."""
    import ctypes
    from ctypes import wintypes

    class SYSTEMTIME(ctypes.Structure):
        _fields_ = [(field, wintypes.WORD) for field in (
            'wYear', 'wMonth', 'wDayOfWeek', 'wDay', 'wHour', 'wMinute', 'wSecond', 'wMilliseconds')]

    class DYNAMIC_TIME_ZONE_INFORMATION(ctypes.Structure):
        _fields_ = [
            ('Bias', wintypes.LONG),
            ('StandardName', wintypes.WCHAR * 32),
            ('StandardDate', SYSTEMTIME),
            ('StandardBias', wintypes.LONG),
            ('DaylightName', wintypes.WCHAR * 32),
            ('DaylightDate', SYSTEMTIME),
            ('DaylightBias', wintypes.LONG),
            ('TimeZoneKeyName', wintypes.WCHAR * 128),
            ('DynamicDaylightTimeDisabled', wintypes.BOOLEAN),
        ]

    information = ctypes.POINTER(DYNAMIC_TIME_ZONE_INFORMATION)
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    convert = kernel32.SystemTimeToTzSpecificLocalTimeEx
    convert.argtypes = [information, ctypes.POINTER(SYSTEMTIME), ctypes.POINTER(SYSTEMTIME)]
    convert.restype = wintypes.BOOL
    zone = DYNAMIC_TIME_ZONE_INFORMATION()
    if key is None:
        read = kernel32.GetDynamicTimeZoneInformation
        read.argtypes = [information]
        read.restype = wintypes.DWORD
        if read(ctypes.byref(zone)) == 0xFFFFFFFF:  # TIME_ZONE_ID_INVALID
            raise OSError(ctypes.get_last_error(), 'the Windows time zone could not be read')
    else:
        listing = ctypes.WinDLL('advapi32', use_last_error=True).EnumDynamicTimeZoneInformation
        listing.argtypes = [wintypes.DWORD, information]
        listing.restype = wintypes.DWORD
        index = 0
        while True:
            if listing(index, ctypes.byref(zone)) != 0:
                raise LookupError(f'Windows has no time zone named {key!r}')
            if zone.TimeZoneKeyName == key:
                break
            index += 1

    def offset(instant: datetime) -> timedelta:
        # SYSTEMTIME carries milliseconds, so the offset is taken at the millisecond.
        utc = instant.astimezone(UTC).replace(tzinfo=None)
        utc = utc.replace(microsecond=utc.microsecond // 1000 * 1000)
        given = SYSTEMTIME(utc.year, utc.month, 0, utc.day, utc.hour, utc.minute, utc.second,
                           utc.microsecond // 1000)
        local = SYSTEMTIME()
        if not convert(ctypes.byref(zone), ctypes.byref(given), ctypes.byref(local)):
            raise OSError(ctypes.get_last_error(), f'Windows could not convert {utc.isoformat()}Z to local time')
        return datetime(local.wYear, local.wMonth, local.wDay, local.wHour, local.wMinute, local.wSecond,
                        local.wMilliseconds * 1000) - utc

    # SYSTEMTIME starts in 1601, and a zone behind UTC needs the day before.
    return Zone(zone.TimeZoneKeyName, offset, datetime(1601, 1, 2, tzinfo=UTC), _LAST)


def _system_zoneinfo() -> Zone:
    from zoneinfo import ZoneInfo

    name = os.environ.get('TZ')
    if name is None:
        if not os.path.exists('/etc/localtime'):
            # A system without a zone file keeps UTC, as its C library does.
            return tzinfo_zone(UTC, 'UTC')
        with open('/etc/localtime', 'rb') as handle:
            return tzinfo_zone(ZoneInfo.from_file(handle, key='localtime'), '/etc/localtime')
    name = name.removeprefix(':')
    if os.path.isabs(name):
        with open(name, 'rb') as handle:
            return tzinfo_zone(ZoneInfo.from_file(handle, key=name), name)
    return tzinfo_zone(ZoneInfo(name), name)


def machine_zone() -> Zone:
    """This machine's zone, or the C runtime's local time when it cannot be read."""
    try:
        return windows_zone() if os.name == 'nt' else _system_zoneinfo()
    except (OSError, LookupError, ValueError) as exc:
        # One line names the cause: a command line without logging would print a whole traceback.
        logger.warning('the time zone could not be read (%s); local times follow the C runtime, '
                       "which applies today's daylight-saving rules to past years", exception_text.reason(exc))
        return c_runtime_zone()


__all__ = ['Zone', 'c_runtime_zone', 'machine_zone', 'tzinfo_zone', 'windows_zone']
