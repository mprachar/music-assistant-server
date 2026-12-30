# Radio-style transitions for Music Assistant smart fades

This branch is an experiment on a personal fork of [Music Assistant](https://github.com/music-assistant/server). It is not an official build, and the Music Assistant team has not agreed to take it. Please don't report problems with it to them.

It adds one advanced switch to smart fades, off by default. With it off, playback is unchanged. With it on, a song plays to its real ending and the next one starts right after it, the way a radio station does it. There is no beat matching.

- After a hard stop, the next song starts once the last hit has rung out.
- A quiet last hit is turned up a little so it is heard.
- A short recorded fade-out is held up so its last words are heard, by 16 dB at most.
- Silence at the start of the next song is skipped.
- There is no compressor or limiter.

## Songs without an analysis

The switch uses the stored smart fades analysis when there is one. If there is none, it uses the loudness measured while the song played. If less than 5 seconds were heard, or anything goes wrong, you get the standard crossfade.

I compared both on 613 song endings. Without an analysis, 568 (93%) start the next song within 0.1 seconds of the analyzed version, and none is off by more than 1 second.

## CPU and memory

I played the same two songs (153 seconds of music) in a container on my PC, limited to a quarter of one CPU core.

| | CPU time | Peak memory |
|---|---|---|
| Standard crossfade | about 14 s | baseline |
| This switch, songs not analyzed | about 15 s | about 90 MB more |

The stream stayed at least 8 seconds ahead, so there were no dropouts. For comparison, the Smart Fades provider used 171 seconds of CPU time and about 1.5 GB of memory to analyze the same two songs, which it does once per song. I have not tried a Raspberry Pi.

## Try it

This is based on the 2.12 development version. Use a separate test server with its own data folder. A data folder it has used may not work with an older version again.

```
docker run --rm --network host -v ma-radio-test:/data \
  -e SERVER_REPO=mprachar/music-assistant-server@smart-fades-radio-transitions \
  ghcr.io/music-assistant/server:dev
```

This is Music Assistant's own [development image](https://contributors.music-assistant.io/server/test/). Don't run it on a machine where Music Assistant is already running, because both use the same ports.

Then open `http://<your server>:8095` and go to Settings, Players, Playback. Turn on crossfade, choose smart crossfade, show the advanced settings and turn on "Radio-style transitions". The audio buffer has to be Balanced or larger, which Music Assistant offers from about 4 GB of RAM.

## Not tested yet

So far this has run with a browser player and simulated players. Tests on Sonos speakers are next.

I wrote the code with Claude and tested it by ear and by measurement. Feedback is welcome in the Music Assistant Discord thread, "Radio DJ Mix".
