#!/usr/bin/env python3
"""Web dropzone & browser-native HTML5 video frame extractor for xLights + Universal FPP Pixel Mapper.

Works with any hardware running FPP (Falcon Player):
  - BeagleBone / PocketBeagle capes (`co-bbbStrings.json`: Falcon, Kulp, Hanson, etc.)
  - Raspberry Pi pixel hats & direct GPIO (`co-pixelStrings.json`: `RPIWS281X`, `DPIPixels`)
  - FPP Universe / Network controllers (`co-universes.json`: `DDP`, `E1.31` / sACN)

Because phone videos (.mp4 / .mov / HEVC / H.264) are decoded natively by the
browser's hardware <video> + <canvas> element, the page steps through the video
at 30fps right in the browser, extracts downsampled RGB24 frames, and POSTs the
frame bundle to this Python server, which immediately runs:
  1. `extract_observations_from_rgb_frames` (locks `All-Off -> All-White` sync pulse,
     finds every LED spot `(u, v)`, decodes `(controller_id, port_id, pixel_id, confidence)`,
     and demixes overlapping LEDs)
  2. `solve_cylinder_360` (reconstructs 360-degree cylinder coordinates, hidden null
     splices, back-hemisphere arcs, and 4-quadrant SubModels)
  3. Writes `live_observations.json`, `live_discovered_fpp.json` (plus `live_discovered_kulp.json`),
     `LiveColumn.xmodel`, and `LiveColumn.svg` to disk so the user can download them immediately!
"""

from __future__ import annotations

import http.server
import json
import os
import traceback
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from codebook import SixColorCodebookConfig
from fpp_generator import build_discovered_fpp_config_from_solve
from solver import solve_cylinder_360, solve_matrix_2d
from video_extractor import RGBFrame, extract_observations_from_rgb_frames
from visualizer import render_svg_diagram
from xlights_exporter import build_xmodel_xml

OUT_DIR = Path("/home/node/.openclaw/workspace/apps/xlights-pixel-mapper/live_capture")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>xLights Universal FPP Pixel Mapper — Video Dropzone</title>
<style>
  :root { color-scheme: dark; }
  body {
    font-family: system-ui, -apple-system, sans-serif;
    background: #0d1117;
    color: #e6edf3;
    max-width: 920px;
    margin: 24px auto;
    padding: 0 16px;
  }
  h1 { font-size: 1.5rem; margin-bottom: 6px; color: #58a6ff; }
  .card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 20px;
    margin-bottom: 18px;
  }
  .dropzone {
    border: 2px dashed #58a6ff;
    border-radius: 10px;
    padding: 28px;
    text-align: center;
    cursor: pointer;
    background: #0d1117;
  }
  .dropzone:hover { background: #1f2937; }
  button, .btn {
    background: #238636;
    color: #fff;
    border: none;
    padding: 10px 18px;
    border-radius: 6px;
    font-weight: 600;
    cursor: pointer;
    text-decoration: none;
    display: inline-block;
    margin-right: 8px;
    margin-top: 8px;
  }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  .btn-blue { background: #1f6feb; }
  pre {
    background: #0d1117;
    padding: 12px;
    border-radius: 6px;
    overflow-x: auto;
    font-size: 0.85rem;
    border: 1px solid #30363d;
  }
  .row { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; margin-top: 10px; }
  label { font-size: 0.9rem; color: #8b949e; }
  input[type="number"], input[type="text"], select {
    background: #0d1117; color: #e6edf3; border: 1px solid #30363d;
    border-radius: 4px; padding: 6px 8px; width: 90px;
  }
  #previewWrap { display: flex; gap: 16px; flex-wrap: wrap; margin-top: 14px; }
  video, canvas { max-width: 320px; border-radius: 6px; border: 1px solid #30363d; }
  .progress { height: 10px; background: #21262d; border-radius: 5px; overflow: hidden; margin-top: 10px; }
  .bar { height: 100%; background: #58a6ff; width: 0%; transition: width 0.1s; }
</style>
</head>
<body>
  <h1>🎄 xLights + Universal FPP Pixel Mapper — Video Dropzone</h1>
  <div class="card">
    <div class="dropzone" onclick="document.getElementById('fileInput').click()">
      <input type="file" id="fileInput" accept="video/*" style="display:none" onchange="handleFile(this.files[0])">
      <div style="font-size:1.1rem;font-weight:600;">Tap or Drag & Drop your Calibration Video (.mov / .mp4)</div>
      <div style="color:#8b949e;font-size:0.85rem;margin-top:6px;">
        Extracts 30fps RGB frames directly in your browser & solves your xLights model for any FPP controller (Pi, BBB/PB, DDP, E1.31)
      </div>
    </div>

    <div class="row">
      <label>FPP Host / IP: <input type="text" id="fppHost" value="192.168.12.2" placeholder="fpp.local or IP" style="width:135px;"></label>
      <label>Protocol:
        <select id="fppProtocol" style="width:95px;">
          <option value="ddp" selected>DDP</option>
          <option value="e131">E1.31</option>
        </select>
      </label>
      <label>FPP Output Type:
        <select id="targetType" style="width:155px;">
          <option value="bbb" selected>BBB Strings (Cape)</option>
          <option value="pi">Pi Pixel Strings (WS281x)</option>
          <option value="dpipixels">Pi DPIPixels</option>
          <option value="ddp">FPP Universes (DDP)</option>
          <option value="e131">FPP Universes (E1.31)</option>
        </select>
      </label>
      <button class="btn-blue" onclick="triggerFlash()">⚡ Fire 5s Countdown + Flash on FPP</button>
    </div>

    <div class="row">
      <label>Total Pixels: <input type="number" id="numPixels" value="300"></label>
      <label>Mode:
        <select id="solveMode" style="width:140px;">
          <option value="cylinder_360" selected>360° Column</option>
          <option value="matrix_2d">2D Net / Matrix</option>
        </select>
      </label>
      <label>White Threshold: <input type="number" id="whiteThresh" value="25"></label>
      <label>Scale Width: <input type="number" id="targetWidth" value="180"></label>
    </div>

    <div class="progress"><div class="bar" id="progBar"></div></div>
    <div id="statusText" style="margin-top:8px;font-size:0.9rem;color:#8b949e;">Waiting for video selection...</div>

    <div id="previewWrap">
      <video id="vid" muted playsinline controls style="display:none"></video>
      <canvas id="canv" style="display:none"></canvas>
    </div>
  </div>

  <div class="card" id="resultCard" style="display:none">
    <h2 style="margin-top:0;font-size:1.2rem;color:#3fb950;">✅ Solved Model & FPP Hardware Bindings</h2>
    <div id="downloadLinks"></div>
    <div id="svgContainer" style="margin-top:14px;overflow-x:auto;"></div>
    <pre id="jsonSummary"></pre>
  </div>

<script>
async function triggerFlash() {
  const st = document.getElementById('statusText');
  const host = (document.getElementById('fppHost').value || '192.168.12.2').trim();
  const proto = document.getElementById('fppProtocol').value || 'ddp';
  st.textContent = `Firing 5-second Magenta countdown + 4.6s discovery sequence on ${host} (${proto.toUpperCase()})...`;
  const res = await fetch(`api/fire?host=${encodeURIComponent(host)}&protocol=${encodeURIComponent(proto)}`, {method: 'POST'});
  const data = await res.json();
  st.textContent = `Flash complete! Sent ${data.packets_sent} ${data.protocol || proto.toUpperCase()} packets to ${host} (${data.config_file || 'FPP'}).`;
}

async function handleFile(file) {
  if (!file) return;
  const st = document.getElementById('statusText');
  const bar = document.getElementById('progBar');
  const vid = document.getElementById('vid');
  const canv = document.getElementById('canv');
  vid.style.display = 'block';
  canv.style.display = 'block';

  // Also upload original video file to server in background for safekeeping
  st.textContent = `Uploading raw ${file.name} (${(file.size/1048576).toFixed(1)} MB) to server & decoding frames...`;
  fetch('api/upload_raw?name=' + encodeURIComponent(file.name), {
    method: 'POST',
    body: file
  }).catch(() => {});

  const url = URL.createObjectURL(file);
  vid.src = url;
  await new Promise((resolve, reject) => {
    vid.onloadedmetadata = resolve;
    vid.onerror = reject;
  });

  const duration = vid.duration;
  const fps = 30;
  const targetW = parseInt(document.getElementById('targetWidth').value || '180', 10);
  const scale = targetW / vid.videoWidth;
  const w = Math.max(32, Math.round(vid.videoWidth * scale));
  const h = Math.max(32, Math.round(vid.videoHeight * scale));
  canv.width = w;
  canv.height = h;
  const ctx = canv.getContext('2d', {willReadFrequently: true});

  const totalFrames = Math.min(600, Math.floor(duration * fps));
  const rgbChunks = [];
  const pxCount = w * h;

  for (let i = 0; i < totalFrames; i++) {
    vid.currentTime = i / fps;
    await new Promise(r => { vid.onseeked = r; });
    ctx.drawImage(vid, 0, 0, w, h);
    const rgba = ctx.getImageData(0, 0, w, h).data;
    const rgb = new Uint8Array(pxCount * 3);
    for (let p = 0, j = 0; p < rgba.length; p += 4, j += 3) {
      rgb[j] = rgba[p];
      rgb[j+1] = rgba[p+1];
      rgb[j+2] = rgba[p+2];
    }
    rgbChunks.push(rgb);
    if (i % 5 === 0 || i === totalFrames - 1) {
      bar.style.width = Math.round(((i + 1) / totalFrames) * 75) + '%';
      st.textContent = `Extracted frame ${i + 1} / ${totalFrames} (${w}x${h} @ ${fps}fps)...`;
      await new Promise(r => setTimeout(r, 0));
    }
  }

  // Pack all frames into one binary buffer with a 16-byte JSON/uint32 header
  const totalBytes = totalFrames * pxCount * 3;
  const combined = new Uint8Array(16 + totalBytes);
  const dv = new DataView(combined.buffer);
  dv.setUint32(0, w, true);
  dv.setUint32(4, h, true);
  dv.setUint32(8, totalFrames, true);
  dv.setUint32(12, fps, true);
  let offset = 16;
  for (const chunk of rgbChunks) {
    combined.set(chunk, offset);
    offset += chunk.length;
  }

  st.textContent = `Sending ${totalFrames} RGB frames (${(combined.byteLength/1048576).toFixed(1)} MB) to solver...`;
  bar.style.width = '85%';

  const numPixels = document.getElementById('numPixels').value || '300';
  const mode = document.getElementById('solveMode').value || 'cylinder_360';
  const whiteThresh = document.getElementById('whiteThresh').value || '25';
  const targetType = document.getElementById('targetType').value || 'bbb';

  const resp = await fetch(`api/solve_frames?num_pixels=${numPixels}&mode=${mode}&white_threshold=${whiteThresh}&target_type=${encodeURIComponent(targetType)}`, {
    method: 'POST',
    headers: {'Content-Type': 'application/octet-stream'},
    body: combined
  });
  const result = await resp.json();
  bar.style.width = '100%';

  if (!result.ok) {
    st.textContent = 'Error: ' + result.error;
    document.getElementById('resultCard').style.display = 'block';
    document.getElementById('jsonSummary').textContent = result.traceback || result.error;
    return;
  }

  st.textContent = `Solved! Decoded ${result.decoded_count} LED spots (t_zero frame ${result.t_zero_frame}).`;
  document.getElementById('resultCard').style.display = 'block';
  document.getElementById('downloadLinks').innerHTML = `
    <a class="btn" href="api/download/LiveColumn.xmodel" download="LiveColumn.xmodel">⬇️ Download LiveColumn.xmodel</a>
    <a class="btn btn-blue" href="api/download/live_discovered_fpp.json" download="live_discovered_fpp.json">⬇️ Download Discovered FPP Config (.json)</a>
    <a class="btn btn-blue" href="api/download/live_observations.json" download="live_observations.json">⬇️ Download Decoded Observations (.json)</a>
  `;
  document.getElementById('svgContainer').innerHTML = result.svg;
  document.getElementById('jsonSummary').textContent = JSON.stringify(result.summary, null, 2);
}
</script>
</body>
</html>
"""


class DropzoneHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            data = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if parsed.path.startswith("/api/download/"):
            fname = Path(parsed.path).name
            fpath = OUT_DIR / fname
            if fpath.exists():
                raw = fpath.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b""

        if parsed.path == "/api/fire":
            from fpp_discovery import stream_fpp_discovery
            qs = parse_qs(parsed.query)
            host = str(qs.get("host", ["192.168.12.2"])[0]).strip() or "192.168.12.2"
            protocol = str(qs.get("protocol", ["ddp"])[0]).strip() or "ddp"
            summary = stream_fpp_discovery(host=host, protocol=protocol, countdown_sec=5)
            out = json.dumps(summary).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return

        if parsed.path == "/api/upload_raw":
            qs = parse_qs(parsed.query)
            name = Path(qs.get("name", ["uploaded_video.mp4"])[0]).name
            target = OUT_DIR / name
            target.write_bytes(body)
            out = json.dumps({"ok": True, "saved": str(target), "bytes": len(body)}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return

        if parsed.path == "/api/solve_frames":
            try:
                qs = parse_qs(parsed.query)
                num_pixels = int(qs.get("num_pixels", ["300"])[0])
                mode = str(qs.get("mode", ["cylinder_360"])[0])
                white_thresh = float(qs.get("white_threshold", ["25.0"])[0])
                target_type = str(qs.get("target_type", ["bbb"])[0])

                import struct
                w, h, num_frames, fps = struct.unpack("<IIII", body[:16])
                raw_rgb = body[16:]
                frame_sz = w * h * 3
                frames = [
                    RGBFrame(height=h, width=w, rgb_bytes=raw_rgb[i * frame_sz : (i + 1) * frame_sz])
                    for i in range(num_frames)
                ]

                cfg = SixColorCodebookConfig(
                    num_pixels=max(num_pixels, 1600),
                    include_controller_port_header=True,
                )
                ext = extract_observations_from_rgb_frames(
                    frames=frames,
                    config=cfg,
                    fps=float(fps),
                    white_threshold=white_thresh,
                )

                discovered_fpp = build_discovered_fpp_config_from_solve(
                    discovered_observations=[r.to_dict() for r in ext.records],
                    target_type=target_type,
                )
                serializable_fpp = {
                    "target_type": target_type,
                    "fpp_config": discovered_fpp["fpp_config"],
                    "kulp_config": discovered_fpp["kulp_config"],
                    "xmodel_bindings": discovered_fpp["xmodel_bindings"],
                }

                # Save raw extracted observations + discovered FPP config
                obs_payload = {
                    "t_zero_frame": ext.t_zero_frame,
                    "fps": ext.fps,
                    "width": w,
                    "height": h,
                    "candidate_spots_count": len(ext.spots),
                    "decoded_spots_count": len(ext.records),
                    "observations": [r.to_dict() for r in ext.records],
                }
                (OUT_DIR / "live_observations.json").write_text(json.dumps(obs_payload, indent=2), encoding="utf-8")
                (OUT_DIR / "live_discovered_fpp.json").write_text(
                    json.dumps(serializable_fpp, indent=2), encoding="utf-8"
                )
                (OUT_DIR / "live_discovered_kulp.json").write_text(
                    json.dumps(serializable_fpp, indent=2), encoding="utf-8"
                )

                # Run 360 cylinder or 2D matrix solver even if very few or 0 spots decoded
                obs_2d = ext.observations
                if not obs_2d:
                    from solver import Observation2D
                    obs_2d = [Observation2D(pixel_id=0, u=0.0, v=0.0, confidence=0.1)]

                if mode == "cylinder_360":
                    solved = solve_cylinder_360(obs_2d, num_pixels=num_pixels)
                else:
                    solved = solve_matrix_2d(obs_2d, num_pixels=num_pixels)

                xmodel_str = build_xmodel_xml(solved, model_name="LiveColumn")
                svg_str = render_svg_diagram(solved, title="Live Column 360 Pixel Map")

                (OUT_DIR / "LiveColumn.xmodel").write_text(xmodel_str, encoding="utf-8")
                (OUT_DIR / "LiveColumn.svg").write_text(svg_str, encoding="utf-8")

                resp_obj = {
                    "ok": True,
                    "t_zero_frame": ext.t_zero_frame,
                    "decoded_count": len(ext.records),
                    "svg": svg_str,
                    "summary": {
                        "video_frames_analyzed": num_frames,
                        "resolution": f"{w}x{h} @ {fps}fps",
                        "t_zero_sync_frame": ext.t_zero_frame,
                        "t_zero_sync_seconds": round(ext.t_zero_frame / max(1, fps), 2),
                        "candidate_led_spots_found": len(ext.spots),
                        "decoded_pixels_count": len(ext.records),
                        "fpp_target_type": target_type,
                        "discovered_ports": discovered_fpp["xmodel_bindings"],
                        "sample_decoded_pixels": obs_payload["observations"][:15],
                    },
                }
            except Exception as exc:
                resp_obj = {
                    "ok": False,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }

            out = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8765"))
    server = http.server.ThreadingHTTPServer(("0.0.0.0", port), DropzoneHandler)
    print(f"Listening on 0.0.0.0:{port}", flush=True)
    server.serve_forever()
