# xLights Deterministic Camera Pixel Mapper (`xlights-pixel-mapper`)

**Zero-AI, deterministic 3D/2D camera-based pixel mapping for xLights and ANY controller running FPP (Falcon Player).**

Works out of the box with **all FPP hardware and output architectures**:
- **BeagleBone / PocketBeagle Capes (`co-bbbStrings.json` / `BBB48String`):** Falcon (`F8-B`, `F16-B`, `F32-B`, `F40D-PB`), Kulp (`K8-B`, `K16A-B`, `K32A-B`, `K4-PB`, `K8-PB`), Hanson (`HE123`), and custom BBB capes.
- **Raspberry Pi Pixel Hats & Direct GPIO (`co-pixelStrings.json`):** `RPIWS281X` (Falcon PiCap, Hanson RPI-28D+, 2-port PiHat) and `DPIPixels` (24-port Raspberry Pi DPI pixel capes).
- **FPP Network / Universe Outputs (`co-universes.json`):** FPP Master/Bridge instances driving **DDP** (UDP `4048`) or **E1.31 sACN** (UDP `5568`) controllers (Falcon F16v3/v4/v5, WLED, ESPPixelStick, QuinLED, Baldrick, SanDevices, HinksPix, AlphaPix).
- **Native Onboard FSEQ Playback (`--upload-fseq --play-fseq`):** Builds and uploads `PixelMapper_Discovery.fseq` v2.0 directly to FPP for standalone sequence playback.

Map wrapped porch columns (`360°` helical wraps), bushes, nets, matrices, and custom props into ready-to-import xLights `.xmodel` files (complete with `Front_90`, `Right_90`, `Back_90`, `Left_90`, and `Null_Splice_Pixels` SubModels) using a **4.6-second flash sequence** and a single phone video.

---

## How Does Video Decoding Work Without AI?

**No AI, LLM, or cloud vision model ever touches your video.**

The entire pipeline is **100% deterministic digital signal processing and geometry**:

1. **Standard Video Demuxing (Browser `<video>` or `ffmpeg`):**
   - Your phone records an `.mp4` or `.mov` file at `30fps`.
   - Either your web browser's built-in HTML5 `<video>` + `<canvas>` decoder (`web_dropzone.py` — **requires zero extra software installed on your PC**) or standard `ffmpeg` (`cli.py`) converts the video frames into a 3D array of raw `(R, G, B)` numbers (`width × height × frames`).
2. **Temporal Background Subtraction (Works in Bright Outdoor Daylight):**
   - For every `(x, y)` pixel in the video, the extractor measures the baseline "LED OFF" background color (even on a sunlit white porch column) and subtracts it out, isolating only the light emitted by the LEDs.
3. **23-Slot Constant-Weight 6-Color Codebook (`4.6s` total at `200ms`/slot):**
   - **Slots 0–1 (`0.4s`):** `All-Off -> All-White` global sync pulse locks frame `t_zero` to the exact video frame without needing audio or timecode sync.
   - **Slots 2–4 (`0.6s`):** 3 base-6 color slots broadcast the **Controller ID (`1..6`)** and **Port ID (`1..36`)** simultaneously across every port.
   - **Slots 5–22 (`3.6s`):** 18 data slots where every pixel (`1..1,600` per port) turns ON in **exactly 8 of the 18 slots** ($\binom{18}{8} = 43,758$ constant-weight combinations) using 6 high-saturation colors (`Red, Green, Blue, Yellow, Cyan, Magenta`) plus a base-6 checksum digit.
   - Because `200ms` is an exact multiple of `20fps` (`4` frames), `30fps` (`6` frames), and `40fps` (`8` frames), there is zero beat frequency between FPP/xLights and a 30fps smartphone camera.
4. **Universal FPP Auto-Detection, Backup, `1,600` Pixels/Port (`20fps`) Expansion, & Auto-Restore:**
   - Before firing, `fpp_discovery.py` auto-detects the FPP platform (`BeagleBone`, `Raspberry Pi`, `Linux`), triggers a full native FPP backup (`POST /api/backups/configuration`), saves local byte-exact copies of `co-bbbStrings.json`, `co-pixelStrings.json`, `co-universes.json`, and `ci-universes.json`, temporarily expands all active ports/universes to **`1,600` pixels per port at `20fps`** (`50ms` frame period, fitting the `48.0ms` WS281x hardware wire transfer time for `1,600` pixels), streams the 5-second countdown + 4.6-second calibration via **DDP** (`4048`) or **E1.31** (`5568`), and **automatically restores your original FPP configuration** in a `try / finally` block.
5. **Deterministic 360° Cylinder & Splice Solver (`solver.py`):**
   - Fits the cylinder axis and radius from front-hemisphere anchor pixels, projects horizontal offset into azimuth $\theta = \arcsin(u / R)$, distinguishes **hidden null-pixel splices** (`HIDDEN_NULL_SPLICE`) from **back-of-column helical wraps** (`OCCLUDED_BACK_ARC`), and writes the `.xmodel` XML and `.svg` preview.

---

## Two Ways Anyone Can Run This (Zero AI Required)

### Option A: Point-and-Click Local Web UI (Zero `ffmpeg` or OpenCV Required)

If you just have Python 3 installed on your laptop/PC (Windows, macOS, or Linux), your web browser already has a hardware H.264/HEVC `.mp4`/`.mov` video decoder built in:

```bash
python3 web_dropzone.py
```

1. Open **`http://localhost:8765`** in Chrome, Edge, Safari, or Firefox.
2. Enter your **FPP Host / IP** (e.g. `fpp.local` or `192.168.12.2`), choose **DDP** or **E1.31**, and click **⚡ Fire 5s Countdown + Flash on FPP** (or run `python3 fpp_discovery.py --host <FPP_HOST>`).
3. Watch the **5 Magenta flashes** (1 per second for 5 seconds) to aim your phone and hit **Record**, followed immediately by the 4.6-second calibration flash.
4. Drag and drop your phone's `.mp4` or `.mov` file straight onto the web page.
5. Your browser steps through the video at `30fps` on an HTML5 `<canvas>`, sends the RGB frames to the local Python solver, and gives you one-click downloads for:
   - `LiveColumn.xmodel` (ready to import into xLights)
   - `live_discovered_fpp.json` (auto-discovered FPP config + Controller/Port/Pixel Count bindings for BBB, Pi, or Universes)
   - `live_observations.json` & interactive 360° SVG preview

---

### Option B: Command-Line (`ffmpeg` + Python CLI)

If you have `ffmpeg` installed (or run via FPP):

#### 1. Fire the Discovery Sequence on Any FPP Controller
Automatically detects `co-bbbStrings.json`, `co-pixelStrings.json`, or `co-universes.json`, backs up your FPP controller, expands all ports to `1,600` pixels/port at `20fps`, streams the 5-second visual countdown + 4.6-second discovery sequence (`--protocol ddp` or `--protocol e131`), and restores your original config:

```bash
python3 fpp_discovery.py --host 192.168.12.2 --protocol ddp --countdown 5 --max-pixels 1600
```

#### 2. Extract Pixel & Port Observations from the Recorded Video
Specify `--target-type` (`bbb`, `pi`, `dpipixels`, `ddp`, or `e131`) to generate the matching FPP output JSON automatically:

```bash
python3 cli.py extract-video \
  --video PXL_20261205_215055481.mp4 \
  --fps 30 \
  --include-header \
  --num-pixels 1600 \
  --target-type bbb \
  --output-observations observations.json \
  --output-discovered-fpp-json discovered_fpp.json
```

#### 3. Solve the 360° Column (or 2D Matrix/Net) into an xLights `.xmodel`
```bash
python3 cli.py solve \
  --mode cylinder_360 \
  --observations observations.json \
  --num-pixels 300 \
  --model-name Column_Right_Port3 \
  --output-xmodel Column_Right_Port3.xmodel \
  --output-svg Column_Right_Port3.svg
```

---

## Real-World Daylight Benchmark (`examples/kulp8_port3_column/`)

Included in `examples/kulp8_port3_column/` is a real-world outdoor daylight capture on an **FPP v9.3 controller (`K8-B` BBB cape)** driving a **300-pixel string wrapped `18.2` helical turns around a white porch column**:
- Automatically identified **Controller `1`, Port `3` (`Column Right`, start channel `19261`)** from the 3-slot header.
- Directly decoded **136 front-hemisphere anchor pixels** in bright daylight and reconstructed all **300 pixels** around `360°` (`Front_90`, `Right_90`, `Back_90`, `Left_90`, and `Null_Splice_Pixels`).

---

## Running Unit Tests

```bash
python3 -m unittest -v test_mapper.py
```
