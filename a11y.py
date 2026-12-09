"""Accessibility helpers based on native wx names, help text and tooltips.

Earlier versions installed a custom ``wx.Accessible`` wrapper and fired MSAA
name-change events manually. With some screen readers that produced a native
COM access violation in ``combase.dll``, so this version deliberately uses the
native wx accessible objects exposed by standard controls instead. Screen
readers still get explicit names, descriptions, tooltips and the normal roles
of wx controls.
"""

from __future__ import annotations

from typing import Callable

import wx


def _help_text(description: str, shortcut: str, tooltip: str | None) -> str:
    text = (tooltip or description or "").strip()
    if shortcut:
        suffix = f"Shortcut: {shortcut}"
        text = f"{text} {suffix}" if text else suffix
    return text or ""


def label(
    control: wx.Window,
    name: str,
    description: str = "",
    role: int | None = None,
    shortcut: str = "",
    value_getter: Callable[[], str] | None = None,
    tooltip: str | None = None,
) -> wx.Window:
    """Give a control a screen-reader name, description and tooltip.

    ``role`` and ``value_getter`` are accepted for compatibility; standard wx
    controls already expose their native role and current value.
    """
    del role, value_getter  # intentionally not overriding native accessibility
    control.SetName(name)
    help_text = _help_text(description, shortcut, tooltip)
    if help_text:
        try:
            control.SetHelpText(help_text)
        except Exception:  # noqa: BLE001 - some custom controls have no help text
            pass
        try:
            control.SetToolTip(wx.ToolTip(help_text))
        except Exception:  # noqa: BLE001
            pass
    return control


def announce(window: wx.Window, message: str) -> None:
    """No-op retained for compatibility.

    Mutating an accessible name at runtime caused a COM access violation with
    some screen readers. Status changes are already exposed natively by the
    wx status bar and by updating the visible status label once.
    """
    del window, message


def focus(control: wx.Window) -> None:
    """Move keyboard focus when safe (e.g. after creating a chat)."""
    try:
        if control.IsShownOnScreen():
            control.SetFocus()
    except Exception:  # noqa: BLE001
        pass
