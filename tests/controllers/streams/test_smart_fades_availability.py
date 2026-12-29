"""Tests for when smart crossfade can be used, with and without radio transitions."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from music_assistant_models.enums import ContentType, CrossfadeMode
from music_assistant_models.media_items import AudioFormat

from music_assistant.constants import CONF_RADIO_TRANSITIONS
from music_assistant.controllers.streams.audio import StreamsAudio
from music_assistant.controllers.streams.controller import StreamsController


@pytest.mark.parametrize(
    ("buffer_size", "provider", "radio_transitions", "available", "active"),
    [
        ("balanced", True, False, True, True),
        ("balanced", False, False, False, False),
        # smart shuffle orders by the analysis, which is not there without the provider
        ("balanced", False, True, True, False),
        ("balanced", True, True, True, True),
        ("minimal", True, False, False, False),
        ("minimal", True, True, False, False),
    ],
)
def test_smart_fades_availability(
    monkeypatch: pytest.MonkeyPatch,
    buffer_size: str,
    provider: bool,
    radio_transitions: bool,
    available: bool,
    active: bool,
) -> None:
    """Radio transitions replace the analysis provider, but not the audio buffer."""
    streams = _streams(monkeypatch, buffer_size, provider, radio_transitions)
    queue = cast("Any", SimpleNamespace(queue_id="queue", crossfade_enabled=True))

    assert streams.smart_fades_available is available
    assert streams.is_smart_fades_active(queue) is active
    expected = CrossfadeMode.SMART_CROSSFADE if available else CrossfadeMode.STANDARD_CROSSFADE
    assert streams.get_crossfade_mode(queue) == expected


@pytest.mark.parametrize(
    ("mode", "radio_transitions", "content_type", "measured"),
    [
        (CrossfadeMode.SMART_CROSSFADE, True, ContentType.PCM_F32LE, True),
        (CrossfadeMode.SMART_CROSSFADE, True, ContentType.PCM_F64LE, False),
        (CrossfadeMode.SMART_CROSSFADE, False, ContentType.PCM_F32LE, False),
        (CrossfadeMode.STANDARD_CROSSFADE, True, ContentType.PCM_F32LE, False),
        (CrossfadeMode.DISABLED, True, ContentType.PCM_F32LE, False),
    ],
)
async def test_only_a_radio_transition_measures_the_track(
    mode: CrossfadeMode, radio_transitions: bool, content_type: ContentType, measured: bool
) -> None:
    """Nothing is measured without need, nor in a format that can not be read."""
    mass = MagicMock()
    mass.streams.radio_transitions = radio_transitions
    pcm_format = AudioFormat(content_type=content_type, sample_rate=44100, bit_depth=32)

    meter = await StreamsAudio(mass)._create_level_meter(mode, pcm_format)

    assert (meter is not None) is measured


def _streams(
    monkeypatch: pytest.MonkeyPatch, buffer_size: str, provider: bool, radio_transitions: bool
) -> StreamsController:
    """Return a streams controller on a server with these settings."""

    def core_value(_domain: str, key: str, _default: Any) -> Any:
        return radio_transitions if key == CONF_RADIO_TRANSITIONS else buffer_size

    analysis = SimpleNamespace(smart_fades_provider_available=provider)
    monkeypatch.setattr(StreamsController, "audio_analysis", analysis)
    streams = StreamsController.__new__(StreamsController)
    streams.mass = MagicMock()
    streams.mass.config.get_raw_core_config_value.side_effect = core_value
    streams.mass.config.get_effective_player_queue_config_value.return_value = (
        CrossfadeMode.SMART_CROSSFADE
    )
    return streams
