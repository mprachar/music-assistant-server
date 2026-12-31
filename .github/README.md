# Radio-style transitions for Music Assistant smart fades

This branch is an experiment on a personal fork of [Music Assistant](https://github.com/music-assistant/server). It is not an official build, and the Music Assistant team has not agreed to take it. Please don't report problems with it to them.

It adds one advanced switch to smart fades, off by default. With it off, playback is unchanged. With it on, songs change over the way a radio DJ does it: the first song plays to its real ending and the next one starts right after it. There is no beat matching.

![The switch in the crossfade settings](radio-style-transitions.png)

## Compare the three

Each video plays the same change between two songs three times: with the standard crossfade, with smart fades, and with this switch on. All of them were recorded from a Music Assistant server running this branch, with both songs analyzed.

**I Believe in Miracles into Stay.** The first song stops hard.

https://github.com/user-attachments/assets/5c20a8fc-5fbd-4621-827b-2cb181251022

**Bohemian Rhapsody into Blitzkrieg Bop.** The first song ends on a quiet last hit.

https://github.com/user-attachments/assets/a3b75a71-9399-41d2-8a18-a3808a286db2

**Every Little Thing She Does Is Magic into Blitzkrieg Bop.** The singer is still going while the recording fades out.

https://github.com/user-attachments/assets/2ba7d003-00e8-4da3-bda9-e867c1822509

**Tainted Love into Where the Streets Have No Name.** A recorded fade-out goes into a long quiet intro.

https://github.com/user-attachments/assets/b94e95fa-dd20-4af3-b8e0-0a02e526aa8e

## What it does at the end of a song

- After a hard stop, the next song starts once the last hit has rung out.
- A quiet last hit is turned up so it is heard, by 8 dB at most.
- A short recorded fade-out is held up so its last words are heard, by 16 dB at most.
- A long fade-out, such as a repeating chorus, is left early.
- If a word is still being sung when the music stops, the next song waits for it, for up to a second.
- Silence at the start of the next song is skipped. An intro that starts almost silent plays under the end of the first song, so there is no gap.
- There is no compressor or limiter.

## What it needs

| | Smart fades | With this switch on |
|---|---|---|
| Smart Fades provider | required | optional |
| Songs analyzed beforehand | both, or you get the standard crossfade | not required, used when it is there |
| Audio buffer | Balanced or larger | Balanced or larger |

Music Assistant offers the Balanced buffer from about 4 GB of RAM.

## Fallbacks

Nothing here waits for an analysis. Each method uses what is there when the song ends:

| Situation | Standard crossfade | Smart fades | With this switch on |
|---|---|---|---|
| Both songs analyzed | fixed length | planned blend, beat-matched where the songs fit | radio-style, from the analysis |
| Only one song analyzed | fixed length | standard crossfade | radio-style, from the analysis where there is one and the audio for the other song |
| No analysis, or no Smart Fades provider | fixed length | standard crossfade | radio-style, from the loudness heard while the song played |
| No analysis and less than 5 seconds heard, for example after skipping to the end | fixed length | standard crossfade | standard crossfade |
| The ending can't be read, or an error while planning the fade | fixed length | standard crossfade | standard crossfade |
| Minimal audio buffer | fixed length | standard crossfade | standard crossfade |

How close is it without an analysis? I compared both ways on 613 song endings. 568 of them (93%) start the next song within 0.1 seconds of the analyzed version, and none is off by more than 1 second. That is when the whole song was heard. After skipping to the last minute it is less exact: 404 (66%) are within 0.1 seconds and 56 are off by more than 1 second.

## CPU and memory

Every row is the same two songs (153 seconds of music) played on a fresh test server in a container on my PC, limited to 1.5 CPU cores and 4 GB. CPU time is for the whole server while it plays both songs. Peak memory is what the whole server used.

| | CPU time | Peak memory |
|---|---|---|
| **Songs played for the first time** | | |
| No crossfade | 13 s | 320 MB |
| Standard crossfade | 15 s | 340 MB |
| This switch, without the Smart Fades provider | 16 s | 410 MB |
| Smart fades, or this switch with the Smart Fades provider | 90 to 200 s | 1,030 to 1,120 MB |
| **Songs played before** | | |
| No crossfade | 8 s | 250 MB |
| Standard crossfade | 8 s | 270 MB |
| This switch, without the Smart Fades provider | 10 s | 350 MB |
| Smart fades, songs analyzed | 9 s | 620 MB |
| This switch, songs analyzed | 9 s | 640 MB |

A first play costs more in every row, because Music Assistant measures the volume of a new song. With the Smart Fades provider it also analyzes the song, once per song. That is the 90 to 200 seconds, and it is the same work with the switch on or off.

In a separate run limited to a quarter of one CPU core, without the provider, the stream with this switch stayed at least 8 seconds ahead of the player.

## Try it

This is based on the 2.12 development version. Use a separate test server with its own data folder. A data folder it has used may not work with an older version again.

```
docker run --rm --network host -v ma-radio-test:/data \
  -e SERVER_REPO=mprachar/music-assistant-server@smart-fades-radio-transitions \
  ghcr.io/music-assistant/server:dev
```

This is Music Assistant's own [development image](https://contributors.music-assistant.io/server/test/). Don't run it on a machine where Music Assistant is already running, because both use the same ports.

Then open `http://<your server>:8095` and go to Settings, Players, Playback. Turn on crossfade, choose smart crossfade, show the advanced settings and turn on "Radio-style transitions".

## Not tested yet

So far this branch has only run with simulated players on a real server. An earlier version of these fades has played in a browser and on an iPad. Tests on Sonos speakers are next. Happy to try other setups as well. Songs from streaming services such as Spotify and Tidal should work the same way, but I have only tested files so far.

I wrote the code with Claude and tested it by ear and by measurement. Feedback is welcome.
