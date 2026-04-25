#!/usr/bin/env python3
"""
Multi-Target Detection & Tracking System
==========================================
AI-enabled system for detecting and tracking 250+ targets in video.

Usage:
    python main.py --video path/to/video.mp4
    python main.py --camera 0
    python main.py --demo

Author: Multi-Target Tracker Team
Version: 0.1.0
"""

import argparse
import sys
import cv2
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import load_config, Config
from src.pipeline import MultiTargetPipeline, draw_tracks, draw_stats
from src.video.video_input import VideoInput, get_video_info


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Multi-Target Detection & Tracking System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Run on video file
    python main.py --video surveillance.mp4

    # Run on webcam
    python main.py --camera 0

    # Run demo with synthetic targets
    python main.py --demo

    # Export tracks after processing
    python main.py --video test.mp4 --export tracks.json
        """
    )
    
    # Input source
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--video", "-v",
        type=str,
        help="Path to video file"
    )
    source_group.add_argument(
        "--camera", "-c",
        type=int,
        help="Camera index (0 for default)"
    )
    source_group.add_argument(
        "--demo", "-d",
        action="store_true",
        help="Run demo with synthetic targets"
    )
    
    # Options
    parser.add_argument(
        "--resolution", "-r",
        type=str,
        choices=["720p", "1080p", "1440p", "4k"],
        default="1080p",
        help="Video resolution (default: 1080p)"
    )
    parser.add_argument(
        "--ir-mode",
        action="store_true",
        help="Enable IR simulation mode"
    )
    parser.add_argument(
        "--export", "-e",
        type=str,
        help="Export tracks to file (JSON or CSV)"
    )
    parser.add_argument(
        "--log-video",
        action="store_true",
        help="Log video to disk"
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without display (for benchmarking)"
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to config file"
    )
    
    return parser.parse_args()


def create_demo_video(width: int = 1280, height: int = 720, num_targets: int = 50):
    """
    Create a demo video generator with synthetic moving targets.
    
    Args:
        width: Frame width
        height: Frame height
        num_targets: Number of synthetic targets
        
    Yields:
        Frames with synthetic targets
    """
    # Initialize random targets
    targets = []
    for i in range(num_targets):
        target = {
            "x": np.random.randint(50, width - 50),
            "y": np.random.randint(50, height - 50),
            "vx": np.random.uniform(-5, 5),
            "vy": np.random.uniform(-5, 5),
            "size": np.random.randint(20, 60),
            "intensity": np.random.randint(100, 255),
        }
        targets.append(target)
    
    frame_count = 0
    max_frames = 1000  # 30+ seconds at 30fps
    
    while frame_count < max_frames:
        # Create background
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Add some noise
        noise = np.random.randint(0, 30, (height, width), dtype=np.uint8)
        frame[:, :, 0] = noise
        frame[:, :, 1] = noise
        frame[:, :, 2] = noise
        
        # Update and draw targets
        for target in targets:
            # Update position
            target["x"] += target["vx"]
            target["y"] += target["vy"]
            
            # Bounce off walls
            if target["x"] < 20 or target["x"] > width - 20:
                target["vx"] *= -1
            if target["y"] < 20 or target["y"] > height - 20:
                target["vy"] *= -1
            
            # Random velocity changes
            if np.random.random() < 0.05:
                target["vx"] += np.random.uniform(-1, 1)
                target["vy"] += np.random.uniform(-1, 1)
                target["vx"] = np.clip(target["vx"], -10, 10)
                target["vy"] = np.clip(target["vy"], -10, 10)
            
            # Draw target
            x = int(target["x"])
            y = int(target["y"])
            size = target["size"]
            intensity = target["intensity"]
            
            cv2.rectangle(
                frame,
                (x - size // 2, y - size // 2),
                (x + size // 2, y + size // 2),
                (intensity, intensity, intensity),
                -1
            )
        
        frame_count += 1
        yield frame


def run_demo(args, config: Config):
    """Run demo with synthetic targets."""
    print("\n" + "="*60)
    print("🎯 Multi-Target Detection & Tracking Demo")
    print("="*60)
    print(f"\n📊 Generating {50} synthetic targets...")
    print(f"📹 Resolution: 1280x720")
    print(f"🔧 IR Mode: {args.ir_mode}")
    print("\nPress 'q' to quit, 'p' to pause\n")
    
    # Create pipeline
    pipeline = MultiTargetPipeline(config)
    
    # Create demo generator
    demo_gen = create_demo_video(1280, 720, 50)
    
    # Create window
    cv2.namedWindow("Multi-Target Tracker Demo", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Multi-Target Tracker Demo", 1280, 720)
    
    paused = False
    frame_count = 0
    
    try:
        for frame in demo_gen:
            if not paused:
                # Process frame
                result = pipeline.process_frame(frame)
                
                # Draw results
                if args.ir_mode:
                    display = result.ir_frame.copy()
                else:
                    display = result.frame.copy()
                
                display = draw_tracks(display, result.tracks)
                display = draw_stats(display, {
                    "fps": result.fps,
                    "confirmed_tracks": result.stats["confirmed_tracks"],
                    "fused_detections": result.stats["fused_detections"],
                    "avg_latency_ms": result.stats["avg_latency_ms"],
                })
                
                frame_count += 1
                
                # Print stats periodically
                if frame_count % 100 == 0:
                    summary = pipeline.get_summary()
                    print(f"Frame {frame_count}: {summary['confirmed_tracks']} tracks, "
                          f"{result.fps:.1f} FPS, {result.latency_ms:.1f}ms latency")
            else:
                display = result.ir_frame if args.ir_mode else result.frame
            
            # Show frame
            cv2.imshow("Multi-Target Tracker Demo", display)
            
            # Handle keyboard
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                paused = not paused
                print("Paused" if paused else "Resumed")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        cv2.destroyAllWindows()
        
        # Print final summary
        summary = pipeline.get_summary()
        print("\n" + "="*60)
        print("📊 Demo Summary")
        print("="*60)
        print(f"Total frames processed: {summary['frame_count']}")
        print(f"Total tracks created: {summary['total_tracks']}")
        print(f"Confirmed tracks: {summary['confirmed_tracks']}")
        print(f"Extended targets: {summary['extended_targets']}")
        print(f"Point targets: {summary['point_targets']}")
        print("="*60 + "\n")
        
        # Export if requested
        if args.export:
            pipeline.export_tracks(args.export)
            print(f"Tracks exported to: {args.export}")


def run_video(args, config: Config):
    """Run on video file or camera."""
    source = args.video or args.camera
    is_file = args.video is not None
    
    print("\n" + "="*60)
    print("🎯 Multi-Target Detection & Tracking System")
    print("="*60)
    
    if is_file:
        # Get video info
        try:
            info = get_video_info(args.video)
            print(f"\n📹 Video: {args.video}")
            print(f"   Resolution: {info['width']}x{info['height']}")
            print(f"   FPS: {info['fps']:.1f}")
            print(f"   Duration: {info['duration_seconds']:.1f}s")
            print(f"   Frames: {info['total_frames']}")
        except Exception as e:
            print(f"Error: Could not open video: {e}")
            return 1
    else:
        print(f"\n📹 Camera: {source}")
    
    print(f"🔧 Resolution: {args.resolution}")
    print(f"🔧 IR Mode: {args.ir_mode}")
    print("\nPress 'q' to quit, 'p' to pause, 's' to save screenshot\n")
    
    # Create pipeline
    pipeline = MultiTargetPipeline(config)
    
    # Load video
    try:
        pipeline.load_video(source, args.resolution)
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    # Start logging if requested
    if args.log_video:
        pipeline.start_logging()
        print("📹 Video logging started")
    
    # Create window (unless no display)
    if not args.no_display:
        cv2.namedWindow("Multi-Target Tracker", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Multi-Target Tracker", 1280, 720)
    
    paused = False
    
    try:
        for result in pipeline.run():
            if not paused:
                # Draw results
                if args.ir_mode:
                    display = result.ir_frame.copy()
                else:
                    display = result.frame.copy()
                
                display = draw_tracks(display, result.tracks)
                display = draw_stats(display, {
                    "fps": result.fps,
                    "confirmed_tracks": result.stats["confirmed_tracks"],
                    "fused_detections": result.stats["fused_detections"],
                    "avg_latency_ms": result.stats["avg_latency_ms"],
                })
                
                # Print stats periodically
                if result.stats["frame"] % 100 == 0:
                    print(f"Frame {result.stats['frame']}: "
                          f"{result.stats['confirmed_tracks']} tracks, "
                          f"{result.fps:.1f} FPS, {result.latency_ms:.1f}ms")
            
            # Show frame (unless no display)
            if not args.no_display:
                cv2.imshow("Multi-Target Tracker", display)
                
                # Handle keyboard
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('p'):
                    paused = not paused
                    print("Paused" if paused else "Resumed")
                elif key == ord('s'):
                    cv2.imwrite("screenshot.png", display)
                    print("Screenshot saved: screenshot.png")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        if not args.no_display:
            cv2.destroyAllWindows()
        
        # Stop logging
        if args.log_video:
            log_stats = pipeline.stop_logging()
            print(f"📹 Video log saved: {log_stats.get('total_frames', 0)} frames")
        
        # Print summary
        summary = pipeline.get_summary()
        print("\n" + "="*60)
        print("📊 Processing Summary")
        print("="*60)
        print(f"Total frames: {summary['frame_count']}")
        print(f"Total tracks: {summary['total_tracks']}")
        print(f"Confirmed tracks: {summary['confirmed_tracks']}")
        print(f"Occluded tracks: {summary['occluded_tracks']}")
        print("="*60 + "\n")
        
        # Export if requested
        if args.export:
            pipeline.export_tracks(args.export)
            print(f"✅ Tracks exported to: {args.export}")
    
    return 0


def main():
    """Main entry point."""
    args = parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Override config with command line args
    if args.ir_mode:
        config.ir_simulation.enabled = True
    
    # Run appropriate mode
    if args.demo:
        return run_demo(args, config)
    else:
        return run_video(args, config)


if __name__ == "__main__":
    sys.exit(main() or 0)
