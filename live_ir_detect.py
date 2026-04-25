#!/usr/bin/env python3
"""
IR DroneNet Live Detection Feed
=================================
Streams live drone detection to your browser via MJPEG.

Usage:
    python live_ir_detect.py --video path/to/video.mp4
    Then open http://localhost:8089 in your browser
"""

import os
import sys
import time
import argparse
import threading
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler

import numpy as np
import cv2
import torch

sys.path.insert(0, str(Path(__file__).parent))
from src.models.dronenet import DroneNet


# Global state
current_frame = None
frame_lock = threading.Lock()
detection_stats = {"frame": 0, "detections": 0, "fps": 0, "total_detections": 0}


class StreamHandler(BaseHTTPRequestHandler):
    """HTTP handler that serves MJPEG stream and dashboard page."""
    
    def log_message(self, format, *args):
        pass  # Suppress logs
    
    def do_GET(self):
        if self.path == '/':
            self.send_dashboard()
        elif self.path == '/stream':
            self.send_stream()
        elif self.path == '/stats':
            self.send_stats()
        else:
            self.send_error(404)
    
    def send_dashboard(self):
        """Serve the main dashboard HTML page."""
        html = """<!DOCTYPE html>
<html>
<head>
    <title>IR Drone Detection - Live Feed</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            background: #0a0a0a;
            color: #00ff88;
            font-family: 'Courier New', monospace;
            display: flex;
            flex-direction: column;
            align-items: center;
            min-height: 100vh;
        }
        .header {
            width: 100%;
            background: linear-gradient(135deg, #0d1117, #161b22);
            border-bottom: 2px solid #00ff88;
            padding: 15px 30px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .header h1 {
            font-size: 22px;
            text-transform: uppercase;
            letter-spacing: 3px;
            text-shadow: 0 0 10px #00ff88;
        }
        .status-dot {
            display: inline-block;
            width: 12px; height: 12px;
            border-radius: 50%;
            background: #00ff88;
            animation: pulse 1.5s infinite;
            margin-right: 8px;
        }
        @keyframes pulse {
            0%, 100% { opacity: 1; box-shadow: 0 0 8px #00ff88; }
            50% { opacity: 0.5; box-shadow: 0 0 2px #00ff88; }
        }
        .feed-container {
            margin: 20px;
            position: relative;
            border: 2px solid #00ff88;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 0 30px rgba(0, 255, 136, 0.15);
        }
        .feed-container img {
            display: block;
            max-width: 90vw;
            max-height: 70vh;
        }
        .stats-bar {
            width: 90vw;
            max-width: 960px;
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 15px;
            margin: 10px 20px;
        }
        .stat-card {
            background: linear-gradient(135deg, #0d1117, #1a2332);
            border: 1px solid #1a3a2a;
            border-radius: 8px;
            padding: 15px;
            text-align: center;
        }
        .stat-card .label { font-size: 11px; color: #666; text-transform: uppercase; }
        .stat-card .value {
            font-size: 28px;
            font-weight: bold;
            color: #00ff88;
            text-shadow: 0 0 8px rgba(0,255,136,0.3);
        }
        .stat-card.alert .value { color: #ff4444; }
        .footer {
            margin-top: auto;
            padding: 10px;
            color: #333;
            font-size: 11px;
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>🎯 IR Drone Detection System</h1>
        <span><span class="status-dot"></span> LIVE FEED</span>
    </div>
    
    <div class="feed-container">
        <img id="feed" src="/stream" alt="Live Detection Feed" />
    </div>
    
    <div class="stats-bar">
        <div class="stat-card">
            <div class="label">Frame</div>
            <div class="value" id="frame">0</div>
        </div>
        <div class="stat-card">
            <div class="label">Detections</div>
            <div class="value" id="detections">0</div>
        </div>
        <div class="stat-card">
            <div class="label">FPS</div>
            <div class="value" id="fps">0</div>
        </div>
        <div class="stat-card">
            <div class="label">Total Detected</div>
            <div class="value" id="total">0</div>
        </div>
    </div>
    
    <div class="footer">DroneNet IR Detection Model v1.0 | Confidence threshold: 0.2</div>
    
    <script>
        setInterval(async () => {
            try {
                const res = await fetch('/stats');
                const data = await res.json();
                document.getElementById('frame').textContent = data.frame;
                document.getElementById('detections').textContent = data.detections;
                document.getElementById('fps').textContent = data.fps.toFixed(1);
                document.getElementById('total').textContent = data.total_detections;
                
                const detCard = document.getElementById('detections').parentElement;
                if (data.detections > 0) {
                    detCard.classList.add('alert');
                    detCard.querySelector('.value').style.color = '#ff4444';
                } else {
                    detCard.classList.remove('alert');
                    detCard.querySelector('.value').style.color = '#00ff88';
                }
            } catch(e) {}
        }, 200);
    </script>
</body>
</html>"""
        self.send_response(200)
        self.send_header('Content-Type', 'text/html')
        self.end_headers()
        self.wfile.write(html.encode())
    
    def send_stream(self):
        """Send MJPEG stream."""
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.end_headers()
        
        while True:
            with frame_lock:
                frame = current_frame
            
            if frame is None:
                time.sleep(0.01)
                continue
            
            _, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            data = jpeg.tobytes()
            
            try:
                self.wfile.write(b'--frame\r\n')
                self.wfile.write(b'Content-Type: image/jpeg\r\n')
                self.wfile.write(f'Content-Length: {len(data)}\r\n\r\n'.encode())
                self.wfile.write(data)
                self.wfile.write(b'\r\n')
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                break
            
            time.sleep(0.03)  # ~30fps max stream rate
    
    def send_stats(self):
        """Send JSON stats."""
        import json
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(detection_stats).encode())


def draw_detections(frame, detections, frame_num, fps_val):
    """Draw HUD-style detection overlay."""
    vis = frame.copy()
    h, w = vis.shape[:2]
    
    for bbox, conf, cls_id in detections:
        x1, y1, x2, y2 = bbox
        
        # Color based on confidence
        if conf > 0.7:
            color = (0, 255, 0)
        elif conf > 0.5:
            color = (0, 255, 255)
        else:
            color = (0, 165, 255)
        
        # Draw tactical-style box
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        
        # Corner markers
        corner_len = min(20, (x2-x1)//4, (y2-y1)//4)
        for cx, cy in [(x1,y1), (x2,y1), (x1,y2), (x2,y2)]:
            dx = corner_len if cx == x1 else -corner_len
            dy = corner_len if cy == y1 else -corner_len
            cv2.line(vis, (cx, cy), (cx+dx, cy), color, 3)
            cv2.line(vis, (cx, cy), (cx, cy+dy), color, 3)
        
        # Label
        label = f"DRONE {conf:.0%}"
        cv2.putText(vis, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Center crosshair
        cx, cy = (x1+x2)//2, (y1+y2)//2
        cv2.drawMarker(vis, (cx, cy), color, cv2.MARKER_CROSS, 25, 2)
    
    # Top info bar
    cv2.rectangle(vis, (0, 0), (w, 40), (0, 0, 0), -1)
    cv2.putText(vis, f"FRAME: {frame_num}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 136), 2)
    cv2.putText(vis, f"FPS: {fps_val:.1f}", (250, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 136), 2)
    
    det_color = (0, 0, 255) if len(detections) > 0 else (0, 255, 136)
    cv2.putText(vis, f"TARGETS: {len(detections)}", (450, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, det_color, 2)
    cv2.putText(vis, "IR DRONE DETECTION", (w - 320, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
    
    return vis


def detection_loop(video_path, model, device, conf, nms, loop_video=True):
    """Run detection on video and update global frame."""
    global current_frame, detection_stats
    
    while True:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Cannot open video: {video_path}")
            return
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_count = 0
        total_det = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            t0 = time.time()
            detections = model.detect(frame, conf_threshold=conf, nms_threshold=nms)
            fps = 1.0 / max(time.time() - t0, 1e-6)
            
            total_det += len(detections)
            
            vis = draw_detections(frame, detections, frame_count, fps)
            
            with frame_lock:
                current_frame = vis
            
            detection_stats = {
                "frame": frame_count,
                "detections": len(detections),
                "fps": round(fps, 1),
                "total_detections": total_det,
            }
            
            if frame_count % 30 == 0 or frame_count == 1:
                print(f"   Frame {frame_count}/{total_frames} | "
                      f"Targets: {len(detections)} | FPS: {fps:.1f}", flush=True)
        
        cap.release()
        
        if not loop_video:
            print("\n✅ Video complete!")
            break
        
        print(f"\n🔄 Looping video...")


def main():
    parser = argparse.ArgumentParser(description="Live IR Drone Detection Feed")
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--model", type=str, default="models/dronenet_ir_best.pth")
    parser.add_argument("--img-size", type=int, default=320)
    parser.add_argument("--conf", type=float, default=0.2)
    parser.add_argument("--nms", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--port", type=int, default=8089)
    parser.add_argument("--no-loop", action="store_true", help="Don't loop the video")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video):
        print(f"❌ Video not found: {args.video}")
        return
    
    if args.device == "mps" and not torch.backends.mps.is_available():
        args.device = "cpu"
    elif args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    
    # Load model
    print(f"\n🔧 Loading IR DroneNet model...")
    model = DroneNet(num_classes=1, img_size=args.img_size)
    checkpoint = torch.load(args.model, map_location=args.device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(args.device)
    model.eval()
    print(f"   ✅ Model loaded")
    
    # Start detection thread
    print(f"\n🚀 Starting detection on: {args.video}")
    det_thread = threading.Thread(
        target=detection_loop,
        args=(args.video, model, args.device, args.conf, args.nms, not args.no_loop),
        daemon=True,
    )
    det_thread.start()
    
    # Start HTTP server
    print(f"\n🌐 Live feed available at: http://localhost:{args.port}")
    print(f"   Open this URL in your browser!")
    print(f"   Press Ctrl+C to stop\n")
    
    server = HTTPServer(('0.0.0.0', args.port), StreamHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n⏹️ Stopped")
        server.shutdown()


if __name__ == "__main__":
    main()
