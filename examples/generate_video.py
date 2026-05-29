import numpy as np
import cv2

VIDEO_PATH = "media/test_video.mp4"
WIDTH, HEIGHT, FPS, DURATION = 720, 720, 24, 5

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(VIDEO_PATH, fourcc, FPS, (WIDTH, HEIGHT))
for frame_idx in range(FPS * DURATION):
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    # Animated coloured circle
    t = frame_idx / FPS
    cx = int(WIDTH  * (0.2 + 0.6 * (t / DURATION)))
    cy = HEIGHT // 2
    color = (
        int(255 * abs(np.sin(t))),
        int(255 * abs(np.cos(t))),
        128,
    )
    cv2.circle(frame, (cx, cy), 300, color, -1)
    # Frame counter text
    cv2.putText(frame, f"Frame {frame_idx:03d}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    writer.write(frame)
writer.release()
print(f"Video saved → {VIDEO_PATH}  ({FPS * DURATION} frames)", flush = True)
