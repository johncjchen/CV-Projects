#!/usr/bin/env python3
"""
CV Projects Launcher

Interactive menu to launch the different computer vision programs.
"""

import subprocess
import sys
import os


def print_header():
    """Print the header."""
    print("\n" + "=" * 60)
    print("   CV PROJECTS - Computer Vision Applications")
    print("=" * 60)


def print_menu():
    """Print the main menu."""
    print("""
Available Programs:

  [1] Eye Attention Tracker
      Monitors if you're looking at the screen.
      Counts how many times you look away for >2 seconds.

  [2] Eye Gaze Screen Position Tracker
      Shows where on the screen you're looking.
      Requires calibration (9-point grid).

  [3] Hand Conductor
      Track your hands and fingers for spatial control.
      Multiple modes: visualization, conductor, drawing, gestures.

  [4] AR Boids
      Augmented reality fish simulation on camera feed.
      Fish react to your hands - flee or gather around them.

  [5] Face Filters
      AR face effects - sunglasses, mustache, cat ears, and more!
      8 different filters with real-time face tracking.

  [6] Motion Art
      Paint with colorful particle trails using your hands.
      Rainbow, fire, sparkle, neon, watercolor, and galaxy brushes.

  [Q] Quit

""")


def run_program(script_name: str, args: list = None):
    """Run a program script."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    script_path = os.path.join(base_dir, script_name)

    cmd = [sys.executable, script_path]
    if args:
        cmd.extend(args)

    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\nProgram interrupted.")
    except Exception as e:
        print(f"\nError running program: {e}")


def main():
    """Main launcher loop."""
    print_header()

    while True:
        print_menu()
        choice = input("Enter your choice (1-6, Q to quit): ").strip().lower()

        if choice == '1':
            print("\nStarting Eye Attention Tracker...")
            print("Options: --minimal (counter only), --look-away-time N (seconds)")
            extra = input("Additional arguments (or press Enter): ").strip()
            args = extra.split() if extra else None
            run_program("eye_attention_tracker/main.py", args)

        elif choice == '2':
            print("\nStarting Eye Gaze Tracker...")
            print("Options: --calibrate (force new calibration), --fullscreen")
            extra = input("Additional arguments (or press Enter): ").strip()
            args = extra.split() if extra else None
            run_program("eye_gaze_tracker/main.py", args)

        elif choice == '3':
            print("\nStarting Hand Conductor...")
            print("Options: --fullscreen, --camera N")
            extra = input("Additional arguments (or press Enter): ").strip()
            args = extra.split() if extra else None
            run_program("hand_conductor/main.py", args)

        elif choice == '4':
            print("\nStarting AR Boids...")
            print("Options: --style [koi|tropical|simple|bird], --num-boids N, --fullscreen")
            extra = input("Additional arguments (or press Enter): ").strip()
            args = extra.split() if extra else None
            run_program("ar_boids/main.py", args)

        elif choice == '5':
            print("\nStarting Face Filters...")
            print("Options: --filter N (1-8), --fullscreen, --camera N")
            extra = input("Additional arguments (or press Enter): ").strip()
            args = extra.split() if extra else None
            run_program("face_filters/main.py", args)

        elif choice == '6':
            print("\nStarting Motion Art...")
            print("Options: --brush N (1-6), --size N, --fullscreen, --no-camera")
            extra = input("Additional arguments (or press Enter): ").strip()
            args = extra.split() if extra else None
            run_program("motion_art/main.py", args)

        elif choice in ('q', 'quit', 'exit'):
            print("\nGoodbye!")
            break

        else:
            print("\nInvalid choice. Please enter 1-6, or Q.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nGoodbye!")
        sys.exit(0)
