"""Tests for the radio transition: where the outgoing track hands over to the next one."""

from __future__ import annotations

import logging
import math
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import numpy as np
import pytest
from music_assistant_models.enums import ContentType, CrossfadeMode
from music_assistant_models.media_items import AudioFormat

from music_assistant.controllers.streams.smart_fades.fades import StandardCrossFade
from music_assistant.controllers.streams.smart_fades.mixer import SmartFadesMixer
from music_assistant.controllers.streams.smart_fades.models import SmartFadeNotApplicable
from music_assistant.controllers.streams.smart_fades.radio_transition import (
    HEARD_INLINE_BYTES,
    Handover,
    LevelMeter,
    Opening,
    RadioTransition,
    find_opening,
    plan_handover,
)
from music_assistant.models.audio_analysis import AudioAnalysisData

if TYPE_CHECKING:
    from music_assistant.controllers.streams.controller import StreamsController

LOGGER = logging.getLogger(__name__)

RATE = 8000
TAIL_SECONDS = 45.0
TRACK_SECONDS = 180.0
PCM_FORMAT = AudioFormat(
    content_type=ContentType.PCM_F32LE, sample_rate=RATE, bit_depth=32, channels=2
)

# 10 seconds of a steady level
LOUD_TAIL = np.full(10 * RATE * 2, 0.1, np.float32).tobytes()

STEADY = AudioAnalysisData(duration=TRACK_SECONDS, rms_energy=[0.1] * 1800)

# points of a level curve: (seconds, dB), joined by straight lines
type Levels = list[tuple[float, float]]

COLD_ENDING: Levels = [(0, -10), (177, -10), (177.05, -90), (180, -90)]
# 2 dB per second: 9 dB down at 154.5, 25 dB down at 162.5
FADE_OUT: Levels = [(0, -10), (150, -10), (180, -70)]
# 3 dB per second: 9 dB down at 153, 30 dB down at 160
SHORT_FADE_OUT: Levels = [(0, -20), (150, -20), (180, -110)]
LAST_HIT: Levels = [
    (0, -10), (150, -10), (152, -40), (168, -40), (168.02, -20), (172, -38), (177, -60), (180, -90),
]  # fmt: skip


@pytest.mark.parametrize(
    ("levels", "expected"),
    [
        pytest.param(COLD_ENDING, 177.0, id="cold ending plays to its last note"),
        pytest.param(SHORT_FADE_OUT, 160.0, id="short recorded fade-out"),
        pytest.param(FADE_OUT, 156.5, id="long recorded fade-out"),
        pytest.param(
            [(0, -10), (150, -10), (151, -25), (180, -25)], 172.0, id="quiet coda of a steady level"
        ),
        pytest.param(
            [(0, -10), (150, -10), (165, -40), (166, -16), (172, -16), (172.1, -90), (180, -90)],
            172.0,
            id="false ending plays on",
        ),
        pytest.param(
            [(0, -10), (170, -10), (170.1, -16), (173, -20), (180, -90)],
            171.5,
            id="last chord rings out",
        ),
    ],
)
def test_handover_follows_the_ending(levels: Levels, expected: float) -> None:
    """The next track starts where the outgoing one has ended."""
    handover = _plan(*_track(levels))

    assert TRACK_SECONDS - TAIL_SECONDS + handover.start == pytest.approx(expected, abs=1.0)
    assert 0 < handover.fade_duration <= 2.5


@pytest.mark.parametrize(
    ("echo_seconds", "delay"), [(0.4, 0.4), (0.9, 0.0)], ids=["short echo", "ringing on"]
)
def test_next_track_waits_for_a_short_echo(echo_seconds: float, delay: float) -> None:
    """The echo of a short last hit is over before the next track, a longer one plays under it."""
    # 8 dB down at once, then 20 dB down when the echo is over
    echo: Levels = [(177.02, -18), (177.02 + echo_seconds, -30), (178.5, -60), (180, -90)]
    tail, heard = _track([(0, -10), (177, -10), *echo])

    start = TRACK_SECONDS - TAIL_SECONDS + _plan(tail, heard).start

    assert start == pytest.approx(177.05 + delay, abs=0.12)


def test_last_hit_is_raised_and_rings_out() -> None:
    """The next track waits for a last hit, which is raised without clipping."""
    tail, heard = _track(LAST_HIT)

    handover = _plan(tail, heard)

    hit = 168.0 - (TRACK_SECONDS - TAIL_SECONDS)
    assert 3.4 <= handover.start - hit <= 6.1
    assert handover.lift is not None
    assert handover.lift.end <= hit
    assert 1.0 <= handover.lift.gain_db <= 8.0
    peak = np.abs(np.frombuffer(tail, "<f4")[int(handover.lift.start * RATE) * 2 :]).max()
    assert peak * 10 ** (handover.lift.gain_db / 20) < 1.0


def test_soft_notes_before_the_last_hit_do_not_hide_it() -> None:
    """A quiet piano that leads up to a gong is no series of hits."""
    ending: Levels = [(0, -10), (150, -10), (152, -30)]
    for note in range(156, 169, 4):
        ending += [(note, -32), (note + 0.02, -24), (note + 2, -32)]
    ending += [(172, -45), (172.05, -24), (177, -36), (178, -90), (180, -90)]

    assert _plan(*_track(ending)).lift is not None


def test_last_beat_of_a_loop_is_not_a_last_hit() -> None:
    """A beat that others came before does not stand alone."""
    loop: Levels = [(0, -10), (150, -10), (152, -40)]
    for beat in range(156, 173, 4):
        loop += [(beat, -40), (beat + 0.02, -20), (beat + 1.5, -40)]
    loop += [(176, -40), (176.1, -90), (180, -90)]

    assert _plan(*_track(loop)).lift is None


def test_click_is_not_a_last_hit() -> None:
    """A click in a quiet ending rings too short to be raised."""
    click: Levels = [
        (0, -10), (150, -10), (152, -50), (168, -50), (168.02, -20), (168.1, -20), (168.15, -70),
        (180, -70),
    ]  # fmt: skip

    assert _plan(*_track(click)).lift is None


def test_one_click_after_the_last_hit_does_not_cancel_it() -> None:
    """A pedal or a stylus is heard after a last hit, but the music does not go on."""
    assert _plan(*_track(_with_sounds_after_the_hit([(174, 0.03)]))).lift is not None


@pytest.mark.parametrize(
    "sounds", [[(173, 0.03), (175, 0.03)], [(174, 1.5)]], ids=["two clicks", "a sound that lasts"]
)
def test_music_after_a_hit_cancels_it(sounds: list[tuple[float, float]]) -> None:
    """A hit that more music follows is not the last one."""
    assert _plan(*_track(_with_sounds_after_the_hit(sounds))).lift is None


def test_short_fade_out_is_held_up() -> None:
    """The ending of a short recorded fade-out is raised until the next track starts."""
    handover = _plan(*_track(SHORT_FADE_OUT))

    assert handover.lift is not None
    assert handover.lift.end == handover.start
    assert handover.lift.gain_db == pytest.approx(16.0, abs=0.5)
    # it rises by 1.8 dB per second
    assert handover.lift.end - handover.lift.start == pytest.approx(8.9, abs=0.3)


@pytest.mark.parametrize(
    ("click_at", "limited"),
    [(-0.5, True), (2.0, True), (4.0, False)],
    ids=["before", "in", "after"],
)
def test_held_up_ending_stays_under_its_peak_limits(click_at: float, limited: bool) -> None:
    """A click in one channel limits the lift until the fade is over, a later one does not."""
    tail, heard = _track([(0, -2), (150, -2), (180, -92)])
    samples = np.frombuffer(tail, "<f4").reshape(-1, 2).copy()
    free = _plan(tail, heard)
    assert free.lift is not None
    samples[int((free.start + click_at) * RATE), 0] = 0.17

    handover = _plan(samples.tobytes(), heard)

    lift = handover.lift
    assert lift is not None
    assert (lift.gain_db < free.lift.gain_db - 0.3) is limited
    times = np.arange(len(samples)) / RATE
    gain = lift.gain_db * np.clip((times - lift.start) / (lift.end - lift.start), 0, 1)
    raised = np.abs(samples).max(axis=1) * 10 ** (gain / 20)
    before = (times >= lift.start) & (times < handover.start)
    during = (times >= handover.start) & (times < handover.start + handover.fade_duration)
    assert 20 * np.log10(raised[before].max()) <= -0.9
    assert 20 * np.log10(raised[during].max()) <= -7.9


@pytest.mark.parametrize("analyzed", [True, False], ids=["analyzed", "not analyzed"])
@pytest.mark.parametrize("seconds", [5, 30])
def test_opening_is_found_in_the_buffered_audio(seconds: int, analyzed: bool) -> None:
    """Silence is cut before the first note, and a quiet start is measured, also in 5 seconds."""
    levels: Levels = [(0, -120), (2, -120), (2.01, -45), (4, -45), (4.01, -10), (180, -10)]
    analysis = _analysis(levels) if analyzed else None

    opening = find_opening(_seconds(_pcm(levels, seconds)), PCM_FORMAT, analysis)

    assert opening.silence == pytest.approx(1.9, abs=0.06)
    # 5 seconds alone do not tell that the start is quiet, so it is not brought forward
    expected = 4.0 if analyzed or seconds == 30 else 2.0
    assert opening.duration == pytest.approx(expected, abs=0.06)


def test_buffer_that_ends_before_the_music_starts_needs_the_analysis() -> None:
    """A long quiet start tells its length only when the analysis knows the loud part."""
    levels: Levels = [(0, -45), (8, -45), (8.01, -10), (180, -10)]
    head = _pcm(levels, 5)

    assert find_opening(_seconds(head), PCM_FORMAT, _analysis(levels)).duration == pytest.approx(
        8, abs=0.2
    )
    assert find_opening(_seconds(head), PCM_FORMAT, None) == Opening()


def test_quiet_first_note_is_not_cut() -> None:
    """Without an analysis only real silence goes."""
    head = _pcm([(0, -50), (2, -50), (2.01, -10), (30, -10)], 30)

    assert find_opening(_seconds(head), PCM_FORMAT, None).silence == 0.0


@pytest.mark.parametrize("head", [b"", bytes(5 * 64000)], ids=["nothing buffered", "all silent"])
def test_opening_without_a_measurement_is_left_alone(head: bytes) -> None:
    """Nothing is cut and nothing starts early on a guess."""
    assert find_opening(_seconds(head), PCM_FORMAT, None) == Opening()
    damaged = AudioAnalysisData(duration=180.0, rms_energy=[float("nan")] * 1800)
    assert find_opening(_seconds(head), PCM_FORMAT, damaged) == Opening()


def test_usual_level_needs_enough_of_the_track() -> None:
    """A track that was hardly heard has no usual level yet."""
    meter = LevelMeter(PCM_FORMAT)
    second = np.full(RATE * 2, 0.1, np.float32).tobytes()

    for _ in range(4):
        meter.add(second)
    assert meter.heard() is None
    for _ in range(2):
        meter.add(second)
    heard = meter.heard()
    assert heard is not None
    assert heard.duration == pytest.approx(6.0)
    assert heard.rms_energy == pytest.approx([0.1] * 1800, abs=0.001)


async def test_a_big_chunk_is_measured_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second of high resolution audio is measured in a thread, a small chunk right away."""
    threads: list[int] = []
    measure = LevelMeter.add

    def add(meter: LevelMeter, chunk: bytes) -> None:
        threads.append(threading.get_ident())
        measure(meter, chunk)

    monkeypatch.setattr(LevelMeter, "add", add)
    meter = LevelMeter(PCM_FORMAT)

    await meter.listen(bytes(HEARD_INLINE_BYTES))
    await meter.listen(bytes(HEARD_INLINE_BYTES + 8))

    assert threads[0] == threading.get_ident()
    assert threads[1] != threading.get_ident()


def test_a_mix_of_hours_has_a_usual_level_too() -> None:
    """The tail of a very long item is still compared with enough points of its curve."""
    minute = _pcm([(0, -10), (60, -10)], 60)
    meter = LevelMeter(PCM_FORMAT)
    for _ in range(150):
        meter.add(minute)
    tail = _pcm([(0, -10), (42, -10), (42.01, -90), (45, -90)], 45)
    meter.add(tail)

    assert _plan(tail, meter.heard(lambda _: 0.0)).start == pytest.approx(42.0, abs=0.1)


@pytest.mark.parametrize("quiet_seconds", [20, 100])
def test_change_of_the_playback_gain_is_not_a_change_of_the_track(quiet_seconds: int) -> None:
    """A track that starts too quiet and is corrected ends like one with the right gain."""
    pcm = np.frombuffer(_pcm(COLD_ENDING, TRACK_SECONDS), np.float32).copy()
    tail, heard = _track(COLD_ENDING)
    pcm[: quiet_seconds * RATE * 2] *= 10 ** (-12 / 20)
    meter = LevelMeter(PCM_FORMAT)
    meter.add(pcm.tobytes())

    curve = meter.heard(lambda seconds: -12.0 if seconds < quiet_seconds else 0.0)

    assert curve is not None
    assert curve.rms_energy == pytest.approx(heard.rms_energy, rel=0.02)
    assert _plan(tail, curve) == _plan(tail, heard)


def test_jump_to_the_end_keeps_the_last_note() -> None:
    """A listener who jumps to 10 seconds before a cold ending still hears all of it."""
    tail, _ = _track(COLD_ENDING)
    ending = tail[-10 * PCM_FORMAT.pcm_sample_size :]
    meter = LevelMeter(PCM_FORMAT)
    meter.add(ending)

    handover = plan_handover(ending, PCM_FORMAT, None, meter.heard())

    # the last note ends 3 seconds before the end of the file
    assert handover.start == pytest.approx(7.0, abs=0.1)


@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_stored_analysis_goes_before_the_heard_level(scale: float) -> None:
    """The analysis decides whatever its scale is, the heard level is only a stand-in."""
    tail, heard = _track(COLD_ENDING)
    _, other = _track([(0, 0), (150, 0), (151, -20), (180, -20)])
    times, dbs = zip(*COLD_ENDING, strict=True)
    levels = np.interp(np.arange(1800) / 10, times, dbs)
    analysis = AudioAnalysisData(
        duration=TRACK_SECONDS, rms_energy=(scale * 10 ** (levels / 20)).tolist()
    )

    stored = plan_handover(tail, PCM_FORMAT, analysis, heard=other)

    assert stored.start == pytest.approx(_plan(tail, heard).start, abs=0.1)


@pytest.mark.parametrize(
    ("sung_until", "delay"), [(170.0, 0.0), (177.5, 0.5), (180.0, 1.0)], ids=["over", "ends", "on"]
)
def test_next_track_waits_for_the_last_word(sung_until: float, delay: float) -> None:
    """A singer finishes the word, but does not hold up the next track for long."""
    # cold, but audible for long enough to wait in
    tail, heard = _track(
        [(0, -10), (177, -10), (177.05, -25), (177.95, -27), (178.1, -45), (180, -90)]
    )
    singing = [float(index / 10 < sung_until) for index in range(1800)]
    analysis = AudioAnalysisData(duration=TRACK_SECONDS, vocal_activity=singing)

    handover = plan_handover(tail, PCM_FORMAT, analysis, heard=heard)

    assert handover.start - _plan(tail, heard).start == pytest.approx(delay, abs=0.1)


@pytest.mark.parametrize(
    ("tones", "delay"),
    [
        pytest.param([(300, 1.0), (6000, 0.1)], 0.6, id="voice"),
        pytest.param([(100, 1.5), (300, 1.0), (6000, 0.1)], 0.0, id="band with a bass"),
        pytest.param([(300, 1.0)], 0.0, id="tone without the highs of speech"),
    ],
)
@pytest.mark.parametrize("known", [None, "singing", "loudness"])
def test_a_voice_is_waited_for_without_an_analysis(
    tones: list[tuple[float, float]], delay: float, known: str | None
) -> None:
    """What sounds like a last word may end, but only when no usable analysis is there."""
    rate = 32000
    pcm_format = AudioFormat(
        content_type=ContentType.PCM_F32LE, sample_rate=rate, bit_depth=32, channels=2
    )
    times = np.arange(60 * rate) / rate
    # 5 dB down at 57 seconds, 9 dB at 57.2, 14 dB at 57.6 and over at 57.9
    level = np.interp(times, [0, 57, 57.01, 57.2, 57.6, 57.9, 60], [0, 0, -5, -9, -14, -21, -90])
    wave = sum(gain * np.sin(2 * np.pi * tone * times) for tone, gain in tones)
    pcm = np.repeat((0.2 * wave * 10 ** (level / 20)).astype(np.float32), 2).tobytes()
    meter = LevelMeter(pcm_format)
    meter.add(pcm)
    heard = meter.heard()
    assert heard is not None
    analysis = {
        None: None,
        "singing": AudioAnalysisData(duration=60.0, vocal_activity=[0.0] * 1800),
        "loudness": AudioAnalysisData(duration=60.0, rms_energy=heard.rms_energy),
    }[known]

    tail = pcm[-int(TAIL_SECONDS * pcm_format.pcm_sample_size) :]
    handover = plan_handover(tail, pcm_format, analysis, heard)

    expected = 57.0 + (0.0 if known else delay)
    assert 60 - TAIL_SECONDS + handover.start == pytest.approx(expected, abs=0.1)


@pytest.mark.parametrize("seconds", [6.0, 10.0])
def test_a_singer_in_a_fade_out_is_not_waited_for(seconds: float) -> None:
    """A recorded fade-out hands over at the same moment with and without singing."""
    levels = [
        (TRACK_SECONDS - seconds * left / 20, -10 + 20 * math.log10(max(left / 20, 0.001)))
        for left in range(20, -1, -1)
    ]
    tail, heard = _track([(0, -10), *levels])
    analysis = AudioAnalysisData(duration=TRACK_SECONDS, vocal_activity=[1.0] * 1800)

    handover = plan_handover(tail, PCM_FORMAT, analysis, heard=heard)

    assert handover.start == pytest.approx(_plan(tail, heard).start)


@pytest.mark.parametrize(
    "rms_energy",
    [None, [0.5] * 20, [float("nan")] * 1800],
    ids=["no curve", "too coarse", "damaged"],
)
def test_unusable_analysis_leaves_the_heard_level(rms_energy: list[float] | None) -> None:
    """A curve that can not tell the usual level is passed over."""
    tail, heard = _track(COLD_ENDING)
    analysis = AudioAnalysisData(duration=TRACK_SECONDS, rms_energy=rms_energy)

    assert plan_handover(tail, PCM_FORMAT, analysis, heard) == _plan(tail, heard)


@pytest.mark.parametrize("seconds", [0, 45], ids=["empty tail", "silent tail"])
def test_unusable_tail_is_not_applicable(seconds: int) -> None:
    """Without a trustworthy answer the mixer has to fall back."""
    tail = bytes(int(seconds * PCM_FORMAT.pcm_sample_size))

    with pytest.raises(SmartFadeNotApplicable):
        _plan(tail, STEADY)


@pytest.mark.parametrize(
    "levels", [SHORT_FADE_OUT, FADE_OUT, LAST_HIT], ids=["held up", "fade-out", "raised hit"]
)
async def test_mixer_renders_the_plan(levels: Levels) -> None:
    """The mixer picks the fade, and the mix is as long as the plan says."""
    tail, heard = _track(levels)
    head = tail[: int(30 * PCM_FORMAT.pcm_sample_size)]
    mixer = _mixer()

    fade = await _build(mixer, tail, heard)
    mixed = b"".join([chunk async for chunk in mixer.mix(fade, head, tail, PCM_FORMAT)])

    assert isinstance(fade, RadioTransition)
    timing = fade.timing_info
    planned = (
        timing.pre_crossfade_duration + timing.crossfade_duration + timing.post_crossfade_duration
    )
    assert len(mixed) / PCM_FORMAT.pcm_sample_size == pytest.approx(planned, abs=0.01)


@pytest.mark.parametrize("db_per_second", [3.0, 3.75, 4.0, 4.25, 4.5, 6.0])
async def test_near_silent_opening_plays_under_a_fade_out_of_any_speed(
    db_per_second: float,
) -> None:
    """A fade-out that is over soon leaves no gap either."""
    tail, heard = _track([(0, -10), (150, -10), (150 + 80 / db_per_second, -90), (180, -90)])
    head = _pcm([(0, -45), (2, -45), (2.01, -10), (30, -10)], 30)
    mixer = _mixer()

    without = (await _build(mixer, tail, heard)).timing_info
    timing = (await _build(mixer, tail, heard, head)).timing_info

    lead = without.pre_crossfade_duration - timing.pre_crossfade_duration
    assert lead == pytest.approx(2.0, abs=0.2)


@pytest.mark.parametrize("stops_at", [168, 172])
def test_silence_after_a_quiet_coda_does_not_make_it_a_fade_out(stops_at: float) -> None:
    """The next track does not come in over a coda that is still playing."""
    coda = [(stops_at - 12, -10), (stops_at - 11.99, -25), (stops_at, -25), (stops_at + 0.01, -90)]

    handover = _plan(*_track([(0, -10), *coda, (180, -90)]))

    assert not handover.stops
    assert not handover.fades_out


async def test_a_track_that_starts_right_away_starts_after_a_fade_out() -> None:
    """The short margin before its first note does not bring it in earlier."""
    tail, heard = _track(SHORT_FADE_OUT)
    head = _pcm([(0, -90), (1, -90), (1.01, -10), (30, -10)], 30)
    mixer = _mixer()

    without = (await _build(mixer, tail, heard)).timing_info
    timing = (await _build(mixer, tail, heard, head)).timing_info

    assert timing.fadein_trimmed_duration == pytest.approx(0.9, abs=0.05)
    assert timing.pre_crossfade_duration == pytest.approx(without.pre_crossfade_duration, abs=0.02)


@pytest.mark.parametrize(
    ("ending", "opening"),
    [(COLD_ENDING, 2.0), (FADE_OUT, 1.9), (SHORT_FADE_OUT, 1.9), (LAST_HIT, 0.0)],
    ids=["stops", "fades out", "held up", "last hit"],
)
async def test_near_silent_opening_plays_under_the_ending(ending: Levels, opening: float) -> None:
    """The next track is heard where the old one hands over, which plays the same until then."""
    tail, heard = _track(ending)
    # near-silent for 2 seconds
    head = _pcm([(0, -45), (2, -45), (2.01, -10), (30, -10)], 30)
    mixer = _mixer()
    plain = await _build(mixer, tail, heard)
    without = plain.timing_info
    alone = b"".join([chunk async for chunk in mixer.mix(plain, head, tail, PCM_FORMAT)])

    fade = await _build(mixer, tail, heard, head)
    mixed = b"".join([chunk async for chunk in mixer.mix(fade, head, tail, PCM_FORMAT)])

    timing = fade.timing_info
    lead = without.pre_crossfade_duration - timing.pre_crossfade_duration
    assert lead == pytest.approx(opening, abs=0.1)
    assert timing.crossfade_duration == pytest.approx(without.crossfade_duration + lead, abs=0.01)
    untouched = int((timing.pre_crossfade_duration + lead) * RATE) * 8
    before = np.frombuffer(mixed[:untouched], np.float32)
    assert before == pytest.approx(np.frombuffer(alone[:untouched], np.float32), abs=0.01)


@pytest.mark.parametrize(
    ("tail_analyzed", "head_analyzed"), [(True, True), (True, False), (False, True), (False, False)]
)
async def test_every_combination_of_analyses_gets_the_transition(
    tail_analyzed: bool, head_analyzed: bool
) -> None:
    """The next track starts at the same moment, however much of the analysis is there."""
    tail, heard = _track(COLD_ENDING)
    opening: Levels = [(0, -120), (1, -120), (1.01, -10), (180, -10)]
    rows = {
        "outgoing": _analysis(COLD_ENDING) if tail_analyzed else None,
        "incoming": _analysis(opening) if head_analyzed else None,
    }

    fade = await _build(_mixer(rows), tail, heard, _pcm(opening, 30))

    assert isinstance(fade, RadioTransition)
    starts = TRACK_SECONDS - TAIL_SECONDS + fade.timing_info.pre_crossfade_duration
    assert starts == pytest.approx(177.0, abs=0.2)
    assert fade.timing_info.fadein_trimmed_duration == pytest.approx(0.9, abs=0.1)


@pytest.mark.parametrize(
    ("tail", "heard"),
    [
        pytest.param(LOUD_TAIL, None, id="too little heard"),
        pytest.param(bytes(len(LOUD_TAIL)), STEADY, id="silent tail"),
        pytest.param(b"", STEADY, id="empty tail"),
    ],
)
async def test_mixer_falls_back_to_the_standard_crossfade(
    tail: bytes, heard: AudioAnalysisData | None
) -> None:
    """A track that gives no answer still gets a fade."""
    assert isinstance(await _build(_mixer(), tail, heard), StandardCrossFade)


@pytest.mark.parametrize("broken", ["analysis", "buffer"])
async def test_an_error_ends_in_the_standard_crossfade(broken: str) -> None:
    """Playback goes on when something the transition reads is broken."""
    tail, heard = _track(COLD_ENDING)
    mixer = _mixer()
    head = _pcm(COLD_ENDING, 30)
    if broken == "analysis":
        lookup = AsyncMock(side_effect=RuntimeError("database is gone"))
        mixer.streams.audio_analysis.get_audio_analysis = lookup  # type: ignore[method-assign]

    fade = await _build(mixer, tail, heard, head, broken_buffer=broken == "buffer")

    assert isinstance(fade, StandardCrossFade)


async def test_silence_is_shorter_at_a_faster_playback_speed() -> None:
    """The buffered audio is at normal speed, what is played over the ending is not."""
    tail, heard = _track(COLD_ENDING)
    head = _pcm([(0, -120), (4, -120), (4.01, -10), (30, -10)], 30)

    fade = await _build(_mixer(), tail, heard, head, playback_speed=2.0)

    assert fade.timing_info.fadein_trimmed_duration == pytest.approx(1.95, abs=0.1)


@pytest.mark.parametrize(("seek_position", "first_buffered_chunk"), [(7, 0), (0, 7)])
async def test_track_that_starts_in_the_middle_has_no_opening(
    seek_position: int, first_buffered_chunk: int
) -> None:
    """Nothing is cut off a track of which the start is not played or not there any more."""
    tail, heard = _track(COLD_ENDING)
    head = _pcm([(0, -120), (2, -120), (2.01, -10), (30, -10)], 30)

    fade = await _build(
        _mixer(),
        tail,
        heard,
        head,
        seek_position=seek_position,
        first_buffered_chunk=first_buffered_chunk,
    )

    assert isinstance(fade, RadioTransition)
    assert fade.timing_info.fadein_trimmed_duration == 0.0


async def test_without_the_setting_nothing_changes() -> None:
    """Smart crossfade does what it did before when radio transitions are off."""
    tail, heard = _track(COLD_ENDING)

    fade = await _build(_mixer(), tail, heard, radio_transition=False)

    assert isinstance(fade, StandardCrossFade)


def _seconds(pcm: bytes) -> list[bytes]:
    """Return audio in chunks of a second, as it is buffered."""
    size = PCM_FORMAT.pcm_sample_size
    return [pcm[start : start + size] for start in range(0, len(pcm), size)]


def _with_sounds_after_the_hit(sounds: list[tuple[float, float]]) -> Levels:
    """Return a quiet ending with a last hit at 168 seconds and other sounds after it."""
    levels: Levels = [(0, -10), (150, -10), (152, -45), (168, -45), (168.02, -22), (171.9, -32)]
    for start, seconds in sounds:
        before = levels[-1][1]
        levels += [(start, before), (start + 0.01, -20), (start + 0.01 + seconds, -20)]
        levels.append((start + 0.02 + seconds, before - 2))
    return [*levels, (178, -60), (180, -90)]


def _analysis(levels: Levels) -> AudioAnalysisData:
    """Return the stored analysis of a track that follows the level curve."""
    times, dbs = zip(*levels, strict=True)
    curve = 10 ** (np.interp((np.arange(1800) + 0.5) / 10, times, dbs) / 20)
    return AudioAnalysisData(duration=TRACK_SECONDS, rms_energy=curve.tolist())


def _plan(tail: bytes, heard: AudioAnalysisData | None) -> Handover:
    """Plan the handover of a track without an analysis."""
    return plan_handover(tail, PCM_FORMAT, None, heard)


def _track(levels: Levels) -> tuple[bytes, AudioAnalysisData]:
    """Return the PCM tail and the heard curve of a track that follows the level curve."""
    pcm = _pcm(levels, TRACK_SECONDS)
    meter = LevelMeter(PCM_FORMAT)
    meter.add(pcm)
    heard = meter.heard()
    assert heard is not None
    return pcm[-int(TAIL_SECONDS * PCM_FORMAT.pcm_sample_size) :], heard


def _pcm(levels: Levels, seconds: float) -> bytes:
    """Return stereo noise that follows the level curve."""
    times = np.arange(int(seconds * RATE)) / RATE
    level_db = np.interp(times, [t for t, _ in levels], [db for _, db in levels])
    noise = np.random.default_rng(1).normal(size=len(times)) / 3
    mono = np.clip(noise, -1, 1) * 10 ** (level_db / 20)
    return np.repeat(mono.astype(np.float32), 2).tobytes()


def _mixer(rows: dict[str, AudioAnalysisData | None] | None = None) -> SmartFadesMixer:
    """Return a mixer on a server with the given stored analyses, by item id."""

    async def get_audio_analysis(item_id: str, *_: Any, **__: Any) -> AudioAnalysisData | None:
        return (rows or {}).get(item_id)

    streams = SimpleNamespace(
        logger=LOGGER, audio_analysis=SimpleNamespace(get_audio_analysis=get_audio_analysis)
    )
    return SmartFadesMixer(cast("StreamsController", streams))


async def _build(
    mixer: SmartFadesMixer,
    tail: bytes,
    heard: AudioAnalysisData | None,
    head: bytes | None = None,
    *,
    radio_transition: bool = True,
    broken_buffer: bool = False,
    seek_position: int = 0,
    first_buffered_chunk: int = 0,
    playback_speed: float = 1.0,
) -> Any:
    """Build the fade into a track of which the head is buffered."""
    buffer = None
    if head is not None:
        size = PCM_FORMAT.pcm_sample_size

        async def read_chunk(index: int) -> bytes:
            if broken_buffer:
                raise RuntimeError("the source is gone")
            return head[index * size : (index + 1) * size]

        buffer = SimpleNamespace(
            first_buffered_chunk=first_buffered_chunk,
            seconds_available=len(head) // size,
            pcm_format=PCM_FORMAT,
            read_chunk_for_analysis=read_chunk,
        )
    outgoing: Any = SimpleNamespace(item_id="outgoing", provider="test")
    incoming: Any = SimpleNamespace(
        item_id="incoming", provider="test", buffer=buffer, seek_position=seek_position
    )
    return await mixer.build(
        fade_in_streamdetails=incoming,
        fade_out_streamdetails=outgoing,
        pcm_format=PCM_FORMAT,
        standard_crossfade_duration=8,
        mode=CrossfadeMode.SMART_CROSSFADE,
        fade_out_data=tail,
        fade_in_bytes_len=int(30 * PCM_FORMAT.pcm_sample_size),
        radio_transition=radio_transition,
        fade_out_heard=heard,
        fade_in_playback_speed=playback_speed,
    )
