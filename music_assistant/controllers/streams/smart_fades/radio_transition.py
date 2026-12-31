"""Smart Fades - Radio transition: a track plays to its ending, then the next one starts."""

from __future__ import annotations

import asyncio
import importlib
import math
import sys
from array import array
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

from music_assistant.controllers.streams.smart_fades.fades import SmartFade
from music_assistant.controllers.streams.smart_fades.filters import (
    FadeInTrimFilter,
    Filter,
    StreamingCrossfadeFilter,
)
from music_assistant.controllers.streams.smart_fades.models import (
    CrossfadeTimingInfo,
    SmartFadeNotApplicable,
)
from music_assistant.controllers.streams.smart_fades.vocal import (
    VocalTimeline,
    parse_vocal_probabilities,
)
from music_assistant.helpers.audio import pcm_to_float
from music_assistant.models.audio_analysis import AudioAnalysisData

if TYPE_CHECKING:
    import logging
    from collections.abc import Callable, Iterable

    import numpy as np
    import numpy.typing as npt
    from music_assistant_models.media_items import AudioFormat

    type FloatArray = npt.NDArray[np.floating]

# The levels and times below were set by ear on rock and pop endings.
# All levels are relative to the usual level of the track.
ENDING_DROP_DB = 9.0
SILENCE_DROP_DB = 45.0
SILENCE_FLOOR_DB = -75.0  # full scale, for a track that is close to silent itself
MAX_FADE_SECONDS = 2.5
MIN_FADE_SECONDS = 0.05

# a long quiet ending is cut short by this much at most, unless it is hardly audible
MAX_LOST_SECONDS = 8.0
BARELY_AUDIBLE_DROP_DB = 25.0

# a recorded fade-out has nothing left to wait for, so it hands over this soon after the drop
FADE_OUT_KEEP_SECONDS = 2.0
FADE_OUT_FALL_DB = 4.0
FADE_OUT_MAX_RISE_DB = 1.5
COMEBACK_RISE_DB = 4.0
COMEBACK_DROP_DB = 13.0

# a short one is held up against its own fade instead, so its last words are still heard: it plays
# on until it is nearly silent, raised to no more than this far below its usual level
HOLD_END_DROP_DB = 30.0
HOLD_MAX_SECONDS = 10.0
HELD_DROP_DB = 12.0
HOLD_MAX_LIFT_DB = 16.0
HOLD_LIFT_DB_PER_SECOND = 1.8
HOLD_MIX_CEILING_DB = -8.0  # its peaks once the next track plays too

# a last chord that only rings out can hand over a little before it has dropped all the way
RING_DROP_DB = 5.0
RING_MAX_SECONDS = 5.0
RING_LEAD_SECONDS = 1.0
NEW_NOTE_RISE_DB = 3.0

# a short last hit still echoes at the drop: the next track waits when that is over this soon
ECHO_DROP_DB = 20.0
MAX_ECHO_SECONDS = 0.5

# the next track waits this long at most for a last word to end, when the analysis hears one
# and the music stops within that time
SINGING_PROBABILITY = 0.5
MAX_WORD_SECONDS = 1.0
# without an analysis, what goes on there is taken for a voice when it has little bass, unlike a
# ringing band, and some of the high sounds of speech; shares of the total power
VOICE_MAX_BASS_DB = -3.0
VOICE_MIN_HIGHS_DB = -27.0
VOICE_HEARD_SECONDS = 0.5
WORD_END_DROP_DB = 14.0

# a last hit that stands alone in a quiet ending is raised, and rings before the handover
HIT_RISE_DB = 15.0
HIT_FLOOR_DB = -30.0
NEW_SOUND_RISE_DB = 5.0
HIT_RING_SECONDS = 3.5
HIT_MAX_RING_SECONDS = 6.0
HIT_FADE_SECONDS = 4.0
MAX_LIFT_DB = 8.0
MIN_LIFT_DB = 1.0
LIFT_DB_PER_SECOND = 1.0
PEAK_CEILING_DB = -1.0

# the start of the incoming track that is still this far below its usual level leaves a gap after
# an ending that stops or fades out, so it plays under that ending instead, up to a maximum
OPENING_DROP_DB = 20.0
MAX_OPENING_SECONDS = 10.0
OPENING_HEARD_SECONDS = 45  # of the incoming track, to tell its usual level
# silence at the start of a track of which the usual level is not known, full scale
LEADING_SILENCE_DB = -60.0
LEADING_MARGIN_SECONDS = 0.1  # keeps the first note whole

# short enough for a listener who jumps to the end: hearing only the ending mostly puts the usual
# level too low, and then the outgoing track plays on longer instead of being cut
MIN_HEARD_SECONDS = 5.0
HEARD_BLOCK_SECONDS = 0.1
STORED_BINS = 1800
HEARD_BIN_BLOCKS = 20  # a long mix gets more bins, so enough of them are in its tail
HEARD_INLINE_BYTES = 400_000  # about a second at 48 kHz; more is measured off the event loop

LEVEL_HOP_SECONDS = 0.01
LEVEL_WINDOW_HOPS = 5
LEVEL_WINDOW_SECONDS = LEVEL_HOP_SECONDS * LEVEL_WINDOW_HOPS


class LevelMeter:
    """
    Measures the loudness curve of a track while it plays, for a track without an analysis.

    It measures like the stored analysis does, so both lead to the same usual level.
    """

    def __init__(self, pcm_format: AudioFormat) -> None:
        """
        Initialize LevelMeter.

        :param pcm_format: Audio format of the chunks.
        """
        self._content_type = pcm_format.content_type
        self._channels = pcm_format.channels
        self._block_frames = int(HEARD_BLOCK_SECONDS * pcm_format.sample_rate)
        self._block_size = self._block_frames * self._channels * pcm_format.bit_depth // 8
        self._pending = bytearray()
        self._levels = array("f")  # 0.14 MB per hour of audio

    @classmethod
    async def create(cls, pcm_format: AudioFormat) -> LevelMeter:
        """
        Return a meter, with numpy loaded off the event loop before the first chunk needs it.

        :param pcm_format: Audio format of the chunks.
        """
        if "numpy" not in sys.modules:
            await asyncio.to_thread(importlib.import_module, "numpy")
        return cls(pcm_format)

    async def listen(self, chunk: bytes) -> None:
        """
        Measure a chunk while the track plays, a big one without holding up the event loop.

        :param chunk: PCM audio, of any length.
        """
        if len(chunk) > HEARD_INLINE_BYTES:
            await asyncio.to_thread(self.add, chunk)
        else:
            self.add(chunk)

    def add(self, chunk: bytes) -> None:
        """
        Measure a chunk of the track.

        :param chunk: PCM audio, of any length.
        """
        # numpy is imported inside the functions here to keep it off the server startup path
        import numpy as np  # noqa: PLC0415

        self._pending.extend(chunk)
        size = len(self._pending) // self._block_size * self._block_size
        if not size:
            return
        samples = pcm_to_float(bytes(self._pending[:size]), self._content_type)
        del self._pending[:size]
        # a matrix product is many times faster here than a mean over the channels
        mono = samples.reshape(-1, self._channels) @ np.full(
            self._channels, 1 / self._channels, np.float32
        )
        blocks = mono.reshape(-1, self._block_frames)
        power = np.einsum("ij,ij->i", blocks, blocks) / self._block_frames
        self._levels.extend((10.0 * np.log10(power + 1e-12)).tolist())

    def heard(self, gain_at: Callable[[float], float] | None = None) -> AudioAnalysisData | None:
        """
        Return what was heard as the loudness curve of an analysis, None when it is too little.

        :param gain_at: Gain in dB the track was played at, by the seconds that were heard until
            then. It can change while a track plays, which is not a change of the track itself.
        """
        import numpy as np  # noqa: PLC0415

        count = len(self._levels)
        duration = count * HEARD_BLOCK_SECONDS
        if duration < MIN_HEARD_SECONDS:
            return None
        # mean power per bin, in the bins of a stored curve
        levels = np.asarray(self._levels, dtype=np.float64)
        total = np.concatenate([[0.0], np.cumsum(10.0 ** (levels / 10.0))])
        edges = np.linspace(0, count, max(STORED_BINS, count // HEARD_BIN_BLOCKS) + 1)
        power = np.diff(np.interp(edges, np.arange(count + 1), total)) / np.diff(edges)
        if gain_at is not None:
            centers = (edges[:-1] + edges[1:]) / 2 * HEARD_BLOCK_SECONDS
            gains = np.array([gain_at(center) for center in centers.tolist()])
            power = np.maximum(power, 0.0) / 10.0 ** (gains / 10.0)
        return AudioAnalysisData(duration=duration, rms_energy=np.sqrt(power).tolist())


@dataclass(frozen=True, slots=True)
class LevelCurve:
    """Short-term levels of a piece of a track in dB, with the moment each window ends."""

    times: FloatArray
    levels: FloatArray

    def last_time_above(self, level: float) -> float:
        """
        Return the last moment the audio is louder than a level, 0 when it never is.

        :param level: The level in dB.
        """
        import numpy as np  # noqa: PLC0415

        above = np.nonzero(self.levels > level)[0]
        return float(self.times[above[-1]]) if len(above) else 0.0

    def first_time_above(self, level: float) -> float | None:
        """
        Return the first moment the audio is louder than a level, None when it never is.

        :param level: The level in dB.
        """
        import numpy as np  # noqa: PLC0415

        above = np.nonzero(self.levels > level)[0]
        if not len(above):
            return None
        return max(0.0, float(self.times[above[0]]) - LEVEL_WINDOW_SECONDS)


@dataclass(frozen=True, slots=True)
class Lift:
    """A gain that rises slowly from 0 dB between two moments of the tail and then holds."""

    start: float
    end: float
    gain_db: float


@dataclass(frozen=True, slots=True)
class Handover:
    """When the next track starts and how long the outgoing one fades under it, in seconds."""

    start: float
    fade_duration: float
    lift: Lift | None = None
    # the outgoing track is loud until the next one starts, or is a recorded fade-out
    stops: bool = False
    fades_out: bool = False


@dataclass(frozen=True, slots=True)
class Opening:
    """How a track starts, in seconds from its first sample."""

    silence: float = 0.0
    # until it is heard well
    duration: float = 0.0


class LiftFilter(Filter):
    """Filter that raises the quiet ending of the outgoing track."""

    output_fadeout_label: str = "fadeout_lift"
    output_fadein_label: str = "fadein_lift"

    def __init__(self, logger: logging.Logger, lift: Lift) -> None:
        """
        Initialize lift filter.

        :param logger: Logger for debug output.
        :param lift: The gain to apply to the outgoing track.
        """
        self.lift = lift
        super().__init__(logger)

    def apply(self, input_fadein_label: str, input_fadeout_label: str) -> list[str]:
        """Raise the outgoing track, leave the incoming one alone."""
        lift = self.lift
        progress = f"clip((t-{lift.start:.3f})/{lift.end - lift.start:.3f}\\,0\\,1)"
        # the gain is set once per frame, so short frames keep each step inaudible
        return [
            f"{input_fadeout_label}asetnsamples=n=1024:p=0,volume=eval=frame:precision=float:"
            f"volume='pow(10\\,{lift.gain_db:.3f}*{progress}/20)'[{self.output_fadeout_label}]",
            f"{input_fadein_label}anull[{self.output_fadein_label}]",  # codespell:ignore anull
        ]

    def __repr__(self) -> str:
        """Return string representation of LiftFilter."""
        return f"Lift({self.lift.gain_db:.1f}dB at {self.lift.end:.2f}s)"


class RadioTransition(SmartFade):
    """Fade that starts the next track at full level where the outgoing one has ended."""

    def __init__(
        self,
        logger: logging.Logger,
        fade_out_data: bytes,
        fade_out_analysis: AudioAnalysisData | None,
        fade_out_heard: AudioAnalysisData | None,
        fade_in_opening: Opening,
    ) -> None:
        """
        Initialize RadioTransition.

        :param logger: Logger for debug output.
        :param fade_out_data: PCM buffer of the outgoing track's tail.
        :param fade_out_analysis: Analysis data for the outgoing track, if there is any.
        :param fade_out_heard: Loudness curve of the outgoing track, measured while it played.
            It is only used when the analysis does not tell the usual level.
        :param fade_in_opening: How the incoming track starts.
        """
        super().__init__(logger)
        self.fade_out_data = fade_out_data
        self.fade_out_analysis = fade_out_analysis
        self.fade_out_heard = fade_out_heard
        self.fade_in_opening = fade_in_opening

    def build(
        self, fade_out_bytes_len: int, fade_in_bytes_len: int, pcm_format: AudioFormat
    ) -> None:
        """
        Build the filter chain and assign ``self.timing_info``.

        Measures the whole outgoing tail, so call it from a thread.

        :param fade_out_bytes_len: Length in bytes of the outgoing track's tail buffer.
        :param fade_in_bytes_len: Length in bytes of the incoming track's head buffer.
        :param pcm_format: Audio format of both input buffers.
        :raises SmartFadeNotApplicable: When the tail gives no answer.
        """
        handover = plan_handover(
            self.fade_out_data, pcm_format, self.fade_out_analysis, self.fade_out_heard
        )
        rate = pcm_format.sample_rate
        tail_duration = fade_out_bytes_len / pcm_format.pcm_sample_size
        head_duration = fade_in_bytes_len / pcm_format.pcm_sample_size
        trim = min(self.fade_in_opening.silence, max(0.0, head_duration - 1.0))
        fade_duration = min(handover.fade_duration, tail_duration, head_duration - trim)
        start = min(handover.start, tail_duration - fade_duration)
        # a near-silent opening plays under the ending, it would be a gap after it
        opening = min(
            self.fade_in_opening.duration - trim, start, head_duration - trim - fade_duration
        )
        if handover.fades_out:
            opening -= LEADING_MARGIN_SECONDS  # its last word ends before the next track is heard
        opening = max(0.0, opening) if handover.stops or handover.fades_out else 0.0
        fade_samples, opening_samples = int(fade_duration * rate), int(opening * rate)
        if fade_samples < 1:
            raise SmartFadeNotApplicable("not enough incoming audio")
        start_samples = int(start * rate) - opening_samples
        overlap_samples = opening_samples + fade_samples
        self.filters = [FadeInTrimFilter(self.logger, trim)] if trim else []
        if handover.lift:
            self.filters.append(LiftFilter(self.logger, handover.lift))
        self.filters.append(
            StreamingCrossfadeFilter(
                self.logger,
                overlap_samples,
                pre_crossfade_samples=start_samples,
                fadeout_delay_samples=opening_samples,
                fadeout_curve="tri",
                fadein_curve="nofade",
            )
        )
        self.timing_info = CrossfadeTimingInfo(
            pre_crossfade_duration=start_samples / rate,
            crossfade_duration=overlap_samples / rate,
            fadein_trimmed_duration=trim,
            post_crossfade_duration=max(0.0, head_duration - trim - overlap_samples / rate),
        )


def plan_handover(
    fade_out_data: bytes,
    pcm_format: AudioFormat,
    analysis: AudioAnalysisData | None,
    heard: AudioAnalysisData | None,
) -> Handover:
    """
    Decide where the outgoing track hands over to the next one.

    :param fade_out_data: PCM buffer of the outgoing track's tail.
    :param pcm_format: Audio format of the buffer.
    :param analysis: Analysis data for the outgoing track, if there is any.
    :param heard: Loudness curve measured while the track played, for when the analysis does not
        tell the usual level.
    :raises SmartFadeNotApplicable: When the tail or the usual level gives no answer.
    """
    try:
        samples = pcm_to_float(fade_out_data, pcm_format.content_type)
    except (KeyError, ValueError) as err:
        raise SmartFadeNotApplicable(f"cannot read the outgoing tail: {err}") from err
    samples = samples.reshape(-1, pcm_format.channels)
    curve = _measure_levels([samples], pcm_format.sample_rate)
    tail_duration = len(samples) / pcm_format.sample_rate
    usual = _stored_usual_level(analysis, curve, tail_duration) if analysis else None
    analyzed = usual is not None
    if usual is None and heard:
        usual = _stored_usual_level(heard, curve, tail_duration)
    if usual is None:
        raise SmartFadeNotApplicable("the usual level of the outgoing track is not known")
    end = curve.last_time_above(max(usual - SILENCE_DROP_DB, SILENCE_FLOOR_DB))
    if not end:
        raise SmartFadeNotApplicable("outgoing tail is silent")
    drop = _skip_ringing(curve, usual, curve.last_time_above(usual - ENDING_DROP_DB))
    if hit := _find_last_hit(curve, usual, drop + 1.0, end - 1.0):
        ending = samples[int(drop * pcm_format.sample_rate) :]
        peak = float(max(ending.max(), -ending.min()))
        return _let_ring(curve, usual, hit, drop, end, peak)
    barely_audible = curve.last_time_above(usual - BARELY_AUDIBLE_DROP_DB)
    start = max(drop, min(barely_audible, end - MAX_LOST_SECONDS))
    fades_out = False
    if start > drop + FADE_OUT_KEEP_SECONDS:
        held = curve.last_time_above(usual - HOLD_END_DROP_DB)
        if held <= drop + HOLD_MAX_SECONDS and _is_fade_out(curve, usual, drop, held):
            return _hold_up(curve, usual, samples, pcm_format.sample_rate, held, end)
        if _is_fade_out(curve, usual, drop, start):
            fades_out = True
            start = drop + FADE_OUT_KEEP_SECONDS
    stops = start <= drop + 1.0
    faded = curve.last_time_above(usual - ECHO_DROP_DB)
    if stops and faded - start <= MAX_ECHO_SECONDS:
        start = max(start, faded)
    # a singer in a recorded fade-out goes on past any handover, so only a quick end is waited for
    ends_quickly = faded - curve.last_time_above(usual - ENDING_DROP_DB) <= MAX_WORD_SECONDS
    if stops and ends_quickly:
        word_end = start
        if analysis and (singing := parse_vocal_probabilities(analysis)):
            tail_start = singing.frame_duration * len(singing.probabilities) - tail_duration
            word_end = _finish_word(singing, tail_start, start)
        elif not analyzed and _sounds_like_a_voice(samples, pcm_format.sample_rate, start):
            word_end = min(
                curve.last_time_above(usual - WORD_END_DROP_DB), start + MAX_WORD_SECONDS
            )
        start = max(start, min(word_end, faded))
    # a fade-out that is over too soon to be left early; the silence after a stop is no fade
    fades_out = fades_out or (not stops and _is_fade_out(curve, usual, drop, end))
    fade_duration = min(max(end - start, MIN_FADE_SECONDS), MAX_FADE_SECONDS)
    return Handover(start, fade_duration, stops=stops, fades_out=fades_out)


def find_opening(
    chunks: list[bytes], pcm_format: AudioFormat, analysis: AudioAnalysisData | None
) -> Opening:
    """
    Return how a track starts.

    The audio gives the exact moments, the analysis the usual level. The analysis alone decides
    when the audio is missing or does not reach the first loud moment.

    :param chunks: PCM audio from the start of the track, as much as there is.
    :param pcm_format: Audio format of the chunks.
    :param analysis: Analysis data for the track, if there is any.
    """
    import numpy as np  # noqa: PLC0415

    stored = _stored_opening(analysis) if analysis else Opening()
    # one chunk at a time, so the audio is not in memory twice
    pieces = (
        pcm_to_float(chunk, pcm_format.content_type).reshape(-1, pcm_format.channels)
        for chunk in chunks
    )
    try:
        curve = _measure_levels(pieces, pcm_format.sample_rate)
    except KeyError, ValueError:
        return stored
    if not len(curve.levels):
        return stored
    usual = _stored_usual_level(analysis, curve) if analysis else None
    if usual is None:
        usual, silence_level = float(np.percentile(curve.levels, 60)), LEADING_SILENCE_DB
    else:
        silence_level = usual - SILENCE_DROP_DB
    audible = curve.first_time_above(silence_level)
    heard = curve.first_time_above(usual - OPENING_DROP_DB)
    if audible is None or heard is None:
        return stored
    return Opening(max(0.0, audible - LEADING_MARGIN_SECONDS), min(heard, MAX_OPENING_SECONDS))


def _stored_opening(analysis: AudioAnalysisData) -> Opening:
    """Return how a track starts from its stored loudness curve alone, which is coarse."""
    import numpy as np  # noqa: PLC0415

    if not analysis.rms_energy or not analysis.duration:
        return Opening()
    levels = _to_db(np.asarray(analysis.rms_energy, dtype=np.float64))
    if not np.isfinite(levels).all():
        return Opening()  # damaged
    usual = np.percentile(levels, 60)
    bin_duration = analysis.duration / len(levels)
    # a bin or two of margin keeps the first note whole
    silence = max(0, int(np.argmax(levels > usual - SILENCE_DROP_DB)) - 2) * bin_duration
    heard = max(0, int(np.argmax(levels > usual - OPENING_DROP_DB)) - 1) * bin_duration
    return Opening(silence, min(heard, MAX_OPENING_SECONDS))


def _measure_levels(pieces: Iterable[npt.NDArray[np.float32]], rate: int) -> LevelCurve:
    """
    Return the short-term levels of audio.

    :param pieces: The audio in frames of all channels, in one or more pieces.
    :param rate: Sample rate of the audio.
    """
    import numpy as np  # noqa: PLC0415

    # in blocks, so a long tail needs no second copy
    hop = int(LEVEL_HOP_SECONDS * rate)
    powers = [np.zeros(1)]
    for piece in pieces:
        blocks = piece[: len(piece) // hop * hop].reshape(-1, hop * piece.shape[1])
        powers.append(np.einsum("ij,ij->i", blocks, blocks) / blocks.shape[1])
    total = np.cumsum(np.concatenate(powers), dtype=np.float64)
    ends = np.arange(LEVEL_WINDOW_HOPS, len(total))
    power = (total[ends] - total[ends - LEVEL_WINDOW_HOPS]) / LEVEL_WINDOW_HOPS
    return LevelCurve(ends * hop / rate, 10.0 * np.log10(power + 1e-12))


def _stored_usual_level(
    analysis: AudioAnalysisData, curve: LevelCurve, tail_duration: float | None = None
) -> float | None:
    """
    Return the usual level of a track from its stored analysis, None when that can not tell.

    It is on the scale of the measured levels.

    :param analysis: Analysis data for the track.
    :param curve: Measured levels of its tail, or of its start.
    :param tail_duration: Length of the tail in seconds, None for the start of the track.
    """
    import numpy as np  # noqa: PLC0415

    if not analysis.rms_energy or not analysis.duration:
        return None
    stored = _to_db(np.asarray(analysis.rms_energy, dtype=np.float64))
    if not np.isfinite(stored).all():
        return None  # damaged
    # the stored curve covers the whole track but has a scale of its own: the bins that
    # were measured too give the offset between the two
    bin_duration = analysis.duration / len(stored)
    measured_start = analysis.duration - tail_duration if tail_duration is not None else 0.0
    power = 10.0 ** (curve.levels / 10.0)
    in_both: list[tuple[float, float]] = []
    for index in range(max(0, int(measured_start / bin_duration) + 2), len(stored) - 1):
        left = index * bin_duration - measured_start
        inside = (curve.times > left) & (curve.times <= left + bin_duration + LEVEL_WINDOW_SECONDS)
        if inside.any():
            measured = 10.0 * np.log10(power[inside].mean())
            in_both.append((float(stored[index]), float(measured - stored[index])))
    if len(in_both) < 10:
        return None  # of another version of the track, or cut short
    # quiet bins are the least exact
    loudest = sorted(in_both)[-max(10, len(in_both) // 3) :]
    return float(np.percentile(stored, 60) + np.median([offset for _, offset in loudest]))


def _skip_ringing(curve: LevelCurve, usual: float, drop: float) -> float:
    """Return the moment of the drop, moved forward when only a last chord rings before it."""
    import numpy as np  # noqa: PLC0415

    ring = (curve.times > curve.last_time_above(usual - RING_DROP_DB)) & (curve.times <= drop)
    if not 0 < ring.sum() * LEVEL_HOP_SECONDS <= RING_MAX_SECONDS:
        return drop
    # averaged over 0.1 s, so the beating of a distorted chord is not taken for a new note
    average = 10.0 * np.log10(np.convolve(10.0 ** (curve.levels / 10.0), np.ones(10) / 10, "same"))
    index = np.nonzero(ring)[0]
    if (average[index] - average[np.maximum(index - 10, 0)]).max() >= NEW_NOTE_RISE_DB:
        return drop
    return max(float(curve.times[index[0]]), drop - RING_LEAD_SECONDS)


def _finish_word(singing: VocalTimeline, tail_start: float, start: float) -> float:
    """Return the start, delayed to the end of a word that is still being sung there."""
    bin_duration = singing.frame_duration
    first = max(0, int((tail_start + start) / bin_duration))
    latest = start + MAX_WORD_SECONDS
    for index, probability in enumerate(singing.probabilities[first:], first):
        if probability < SINGING_PROBABILITY:
            return min(max(start, index * bin_duration - tail_start), latest)
    return latest


def _sounds_like_a_voice(samples: npt.NDArray[np.float32], rate: int, start: float) -> bool:
    """
    Return whether the audio from a moment on is more likely a voice than a ringing band.

    :param samples: The tail, in frames of all channels.
    :param rate: Sample rate of the tail.
    :param start: The moment, in seconds from the start of the tail.
    """
    import numpy as np  # noqa: PLC0415

    first = int(start * rate)
    mono = samples[first : first + int(VOICE_HEARD_SECONDS * rate)].mean(axis=1)
    if len(mono) < HEARD_BLOCK_SECONDS * rate:
        return False
    power = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
    frequency = np.fft.rfftfreq(len(mono), 1 / rate)

    def share(low: float, high: float) -> float:
        inside = power[(frequency >= low) & (frequency < high)].sum()
        return float(10.0 * np.log10((inside + 1e-12) / (power.sum() + 1e-12)))

    return share(20, 200) < VOICE_MAX_BASS_DB and share(5000, 16000) > VOICE_MIN_HIGHS_DB


def _find_last_hit(
    curve: LevelCurve, usual: float, earliest: float, latest: float
) -> tuple[float, float] | None:
    """
    Find a last hit that stands alone in a quiet ending, such as a closing gong.

    :param curve: Measured levels of the tail.
    :param usual: Usual level of the track.
    :param earliest: First moment the hit can start.
    :param latest: Last moment the hit can start.
    :return: Moment of the hit and its level against the usual one, None without a hit.
    """
    import numpy as np  # noqa: PLC0415

    times, levels = curve.times, curve.levels - usual
    steps = levels[5:] - levels[:-5]
    hits: list[tuple[float, float, float, bool, bool]] = []
    for i in np.nonzero(steps > 3.0)[0]:
        # a hit starts at the steepest moment of its surroundings
        nearby = slice(max(0, i - 20), i + 21)
        if not earliest <= times[i] <= latest or steps[i] < steps[nearby].max() or i < 50:
            continue
        peak = i + int(np.argmax(levels[i : i + 35]))
        before = float(np.median(levels[i - 50 : i - 8]))
        # a click is over by then, a hit still rings
        rings = float(np.median(levels[peak + 30 : peak + 80])) > HIT_FLOOR_DB
        sounds_on = float(np.median(levels[i + 30 : i + 80])) > before + NEW_NOTE_RISE_DB
        hits.append((float(times[i]), float(levels[peak]), levels[peak] - before, rings, sounds_on))
    big = [hit for hit in hits if hit[2] >= HIT_RISE_DB and hit[3]]
    if not big:
        return None
    when, level = big[-1][:2]
    later = [
        sounds_on
        for time, other, rise, _, sounds_on in hits
        if time > when + 0.4 and other > level - 6.0 and rise > NEW_SOUND_RISE_DB
    ]
    if len(later) > 1 or any(later):
        return None  # the music goes on after it, which a single click does not count for
    if any(hit[0] < when - 0.4 and hit[1] > level - 6.0 for hit in big):
        return None  # one of a series, such as the beats of a drum loop
    return when, level


def _let_ring(
    curve: LevelCurve, usual: float, hit: tuple[float, float], drop: float, end: float, peak: float
) -> Handover:
    """
    Return the handover after a last hit that has rung out, with the lift that leads up to it.

    :param curve: Measured levels of the tail.
    :param usual: Usual level of the track.
    :param hit: Moment of the hit and its level against the usual one.
    :param drop: Moment the ending turned quiet.
    :param end: Moment the tail turns silent.
    :param peak: Highest sample after the drop.
    """
    when, level = hit
    rung_out = curve.last_time_above(usual + level - ENDING_DROP_DB)
    start = min(max(rung_out, when + HIT_RING_SECONDS), when + HIT_MAX_RING_SECONDS, end)
    fade_duration = min(max(end - start, MIN_FADE_SECONDS), HIT_FADE_SECONDS)
    # the gain stays under the measured peak, so the lift needs no limiter
    gain_db = min(
        MAX_LIFT_DB,
        -level - 6.0,
        (when - drop) * LIFT_DB_PER_SECOND,
        PEAK_CEILING_DB - 20.0 * math.log10(peak),
    )
    lift = Lift(drop, when - 0.3, gain_db) if gain_db >= MIN_LIFT_DB else None
    return Handover(start, fade_duration, lift)


def _hold_up(
    curve: LevelCurve,
    usual: float,
    samples: npt.NDArray[np.float32],
    rate: int,
    start: float,
    end: float,
) -> Handover:
    """
    Return the handover near the end of a short recorded fade-out, which is raised until then.

    :param curve: Measured levels of the tail.
    :param usual: Usual level of the track.
    :param samples: The tail, in frames of all channels.
    :param rate: Sample rate of the tail.
    :param start: Moment the next track starts, where the lift is at its highest.
    :param end: Moment the tail turns silent.
    """
    import numpy as np  # noqa: PLC0415

    fade_duration = min(max(end - start, MIN_FADE_SECONDS), MAX_FADE_SECONDS)
    last_second = (curve.times > start - 1.0) & (curve.times <= start)
    sunk = usual - float(np.median(curve.levels[last_second]))
    # the peaks that are raised, until the fade is over
    hop = int(LEVEL_HOP_SECONDS * rate)
    first = max(0, int((start - HOLD_MAX_LIFT_DB / HOLD_LIFT_DB_PER_SECOND) / LEVEL_HOP_SECONDS))
    raised = samples[first * hop : int((start + MAX_FADE_SECONDS) * rate)]
    blocks = raised[: len(raised) // hop * hop].reshape(-1, hop * samples.shape[1])
    peaks = _to_db(np.maximum(blocks.max(axis=1), -blocks.min(axis=1)))
    # a moment before the start has that much less gain, so no peak needs a limiter
    lead = np.maximum(0.0, start - (first + np.arange(len(peaks))) * LEVEL_HOP_SECONDS)
    ceiling = np.where(lead > 0.0, PEAK_CEILING_DB, HOLD_MIX_CEILING_DB)
    room = float((ceiling - peaks + lead * HOLD_LIFT_DB_PER_SECOND).min())
    gain_db = min(HOLD_MAX_LIFT_DB, sunk - HELD_DROP_DB, room)
    if gain_db < MIN_LIFT_DB:
        return Handover(start, fade_duration, fades_out=True)
    lift = Lift(max(0.0, start - gain_db / HOLD_LIFT_DB_PER_SECOND), start, gain_db)
    return Handover(start, fade_duration, lift, fades_out=True)


def _is_fade_out(curve: LevelCurve, usual: float, drop: float, start: float) -> bool:
    """Return whether the ending only gets quieter, unlike a coda or a false ending."""
    import numpy as np  # noqa: PLC0415

    ending = curve.levels[curve.times > drop] - usual
    second = round(1.0 / LEVEL_HOP_SECONDS)
    seconds = np.median(np.lib.stride_tricks.sliding_window_view(ending, second)[::10], axis=1)
    comes_back = seconds > np.minimum.accumulate(seconds) + COMEBACK_RISE_DB
    if (comes_back & (seconds > -COMEBACK_DROP_DB)).any():
        return False
    until_start = ending[: round((start - drop) / LEVEL_HOP_SECONDS)]
    quarters = [float(np.median(part)) for part in np.array_split(until_start, 4)]
    return quarters[-1] <= quarters[0] - FADE_OUT_FALL_DB and all(
        after < before + FADE_OUT_MAX_RISE_DB for before, after in pairwise(quarters)
    )


def _to_db(amplitude: FloatArray) -> FloatArray:
    """Return amplitudes in dB."""
    import numpy as np  # noqa: PLC0415

    level: FloatArray = 20.0 * np.log10(np.maximum(amplitude, 1e-6))
    return level
