# Moonlit Lake — Phone Wallpaper Video

A seamless, vertical live-wallpaper video made from a single night-lake photograph.

[![Cover frame](output/cover.jpg)](output/moonlit-lake-wallpaper-1080x2400.mp4)

**Download page:** [moonlit-lake-download-pobot8.freebuff.site](https://moonlit-lake-download-pobot8.freebuff.site/) — watch the loop and download the video or cover.

**Direct files:** [moonlit-lake-wallpaper-1080x2400.mp4](output/moonlit-lake-wallpaper-1080x2400.mp4) · [cover.jpg](output/cover.jpg)

## Specifications

| Property | Value |
| --- | --- |
| Resolution | 1080 × 2400 (9:20 portrait) |
| Length | 15.0 seconds, seamless loop (450 frames) |
| Frame rate | 30 fps |
| Video | H.264 High @ Level 4.2, yuv420p, BT.709 limited range |
| Audio | None (silent wallpaper) |
| Bitrate / size | about 6.5 Mb/s, 11.7 MiB |
| Container | MP4 with fast-start (moov before mdat) |

## What moves

- **Sky:** existing clouds slowly bend and drift under travelling wind fields while the Moon stays rigid and sharp. Thin, moonlit cloud wisps drift across the cloud bank.
- **Moon and stars:** the halo breathes gently; stars twinkle at different rates; one faint meteor crosses the upper-right sky around 0:09.0–0:09.8.
- **Water:** ripples move toward the shore with layered waves, and the Moon's reflection shimmers and sways.
- **Shore:** low mist drifts in both directions over the waterline.
- **Camera:** a slow 3% breathing push-in and a few pixels of sway keep the frame alive.

Every animation uses whole cycles per loop, so the last frame flows into the first. A static fine dither protects dark gradients from banding.

## Using it as a phone wallpaper

The file has no audio and a standard H.264/yuv420p profile for broad phone support. Use a live-wallpaper or video-wallpaper app, or your phone's built-in video wallpaper feature, and pick this MP4. Enable looping in the app if it asks.

## Files

| Path | Purpose |
| --- | --- |
| `output/moonlit-lake-wallpaper-1080x2400.mp4` | Final wallpaper video |
| `output/cover.jpg` | First frame at full resolution |
| `assets/source.jpg` | Original 720 × 1600 image supplied for the project |
| `scripts/render_wallpaper.py` | Complete renderer and encoder |
| `site/` | Download page source (HTML, CSS, worker, manifest, build script) |
| `requirements.txt` | Python packages needed to rebuild |

## Rebuild

Requires Python 3.10+ (tested on Python 3.12). FFmpeg comes from the `imageio-ffmpeg` wheel, so no system FFmpeg is needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 scripts/render_wallpaper.py
```

The full render takes about 75–100 seconds on a cloud CPU and writes both the MP4 and `output/cover.jpg`. A GitHub Actions workflow (`.github/workflows/build-wallpaper.yml`) rebuilds and commits both files whenever the renderer changes; it can also be started by hand from the Actions tab. Useful options:

```bash
# Quick preview frames at chosen points in the loop (0 to 1)
python3 scripts/render_wallpaper.py --stills 0,0.25,0.5,0.62 --stills-dir work/preview

# Faster half-size draft
python3 scripts/render_wallpaper.py --width 540 --height 1200 --seconds 15 --out work/draft.mp4
```

Run `python3 scripts/render_wallpaper.py --help` for all options (`--width`, `--height`, `--fps`, `--seconds`, `--preset`, `--crf`, `--seed`).

## How it works

1. The source image is upscaled to a slightly oversized 1166 × 2592 working canvas (1.08× margin).
2. The sky is warped with periodic wind fields, faded to zero at the treetops and blended to rigid motion inside the Moon disk. Water is warped with layered travelling ripple waves that grow toward the viewer.
3. Screen-blended layers add the Moon's breathing glow, reflection glints, two wispy cloud layers, two counter-drifting mist layers, twinkling stars, and the meteor. All noise tiles are periodic in the horizontal axis and scroll a whole number of tiles per loop.
4. A periodic camera transform crops from the canvas to 1080 × 2400. Static dither is added, plus a small pre-encode lift that offsets shadow clipping in 4:2:0 conversion.
5. Frames are piped as raw BGR to libx264. Color is converted explicitly to BT.709 limited-range yuv420p and tagged in the stream.

### Loop check

The rendered frames are mathematically periodic. In the encoded 450-frame MP4, the seam (frame 449 → 0) differs by a median of 1.0 code values, a 99th percentile of 5.0, and a mean of 1.04. The keyframe boundary at frame 59 → 60 is almost the same (median 1.0, 99th percentile 5.0, mean 1.00). Both come from H.264 re-quantizing fine texture; there is no visible jump, and no ghost or duplicate frame is needed.

## Download page

The page in `site/` is a small static site with a worker that adds download headers. It previews the wallpaper in a phone frame and offers the MP4 and cover as downloads. To build the hosted files locally:

```bash
bash site/build.sh
```

This writes `site-dist/` (ignored by Git), copying the page files and the rendered outputs into the layout in `site/manifest.json`. The live page is at <https://moonlit-lake-download-pobot8.freebuff.site/>.

## Source image

The source still was supplied by the requester for this project. All motion layers are generated by the included script; no stock footage, AI video service, or external music is used.
