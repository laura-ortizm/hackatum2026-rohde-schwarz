# Task 1: pitch script (TumTumSahur)

About 778 words in total, roughly 6.0 minutes at 130 words per minute.

### 1. Millimetre tracking

Our Task 1 result: 1.678 millimetres mean position error and 0.185 degrees mean orientation error on the ten training recordings, scored with our replica of the organisers’ metric. Stereo visual odometry, a bundle adjustment with gyroscope and accelerometer terms, and ensembles, including Laura’s ORB-SLAM3 in the calm recordings.

### 2. The task

The task: estimate where the left camera was, position and orientation, at every frame, from a ZED X Mini stereo pair and an IMU. The score is the mean position error after a rigid alignment and, separately, the mean orientation error after a constant rotation. The picture is seq10, the fast training recording, from above: the reference in white, visual odometry in blue-grey, our final estimate in cyan.

### 3. Our pipeline

Four stages. Laura and Esteban built the stereo visual odometry front-end and its feature tracks. Varvara’s bundle adjustment solves keyframe poses and 3D points together, and Carles added the gyroscope and the accelerometer into it, with the gyro bias that our own odometry estimates, Esteban’s overnight find. Then we average: two bundle adjustments for positions, four runs for orientations, and Laura’s ORB-SLAM3 stereo joins in the calm recordings, where it agrees with us within 2 mm. Every retained stage was evaluated on all ten training recordings.

### 4. 2.47 → 1.678 mm

How we got there, on the ten training recordings. The front-end alone: 2.47 millimetres. Bundle adjustment: 2.35. The gyroscope inside the bundle adjustment is the biggest single step, 1.98. The accelerometer 1.89, denser keyframes 1.86, two bundle adjustments on different tracks 1.82, ORB-SLAM3 averaged in the calm recordings 1.71, the gyro bias estimated by our own odometry 1.695, mostly in the fast recording, and three ORB-SLAM3 runs averaged instead of one, 1.678. Orientation goes from 0.215 to 0.185 degrees.

### 5. One optimisation

The back-end is one optimisation over keyframe poses and the 3D points they observe, with frames in between refined afterwards. It minimises the reprojection error in both images with a Huber loss, plus gyroscope and accelerometer terms weighted by their noise. We wrote our own Levenberg–Marquardt solver with analytic Jacobians and a Schur elimination of the points. On synthetic data built from real poses, with 0.3 pixel noise and 3 percent outliers, it brings 5.67 millimetres down to 0.18.

### 6. The IMU helps

The IMU is our second witness. Putting the gyroscope inside the bundle adjustment takes the fast recording from 9.4 to 5.9 millimetres; we chose its weight with this sweep, and calm recordings do not change. The preintegrated accelerometer, with lever arm, bias and gravity, then takes the mean from 1.98 to 1.89. The camera–IMU time offset differs per recording, so we estimate it for each one from our own odometry.

### 7. Per recording

Per recording: the calm ones end between 0.9 and 1.8 millimetres. The one fast recording, seq10, was the hard case: the front-end had 10.2 millimetres, and with the IMU inside the bundle adjustment we more than halve it, to 4.8.

### 8. The reference jumps

We also learned about the reference. In eight of ten recordings its orientation jumps about 1.2 seconds after start, consistent with the ZED software refining gravity; we chose not to imitate it. A three-cornered-hat estimate suggests about 1.3 millimetres RMS of reference error in calm recordings, under assumptions we could not verify, so we do not treat it as a floor.

### 9. Tried, dropped

We tested more ideas than we kept. Smoothing with a cross-validated motion prior gave a negligible gain. Recalibrating the gyro against the reference made the fast recording worse. A global scale correction had more scatter between recordings than effect. One bundle adjustment on three merged track sets double-counts correlated observations. And averaging ORB-SLAM3 everywhere would make the fast recording worse, which is why it only joins where it agrees with us. Everything is logged in RESULTS.md.

### 10. Why millimetres

Why we cared about millimetres: the device is a radar. We simulated 3 to 10 GHz radar echoes from a real hand-held path and focused them three ways. In this idealised simulation, our tracking gives an image highly similar to the reference-path reconstruction, correlation 0.99; without tracking only rings remain. Our Task 2 pitch, DrySight, builds a product on exactly this.

### 11. Limits

Honest limits: fast motion is still our largest error, seq10 in training and seq19 in the test set, where we keep our own IMU-based estimate. We do not know the test accuracy. ORB-SLAM3 is non-deterministic and we used one run per recording, only where it agrees with us. And the reference has its own error, which we could only estimate.

### 12. k-close

1.678 millimetres and 0.185 degrees on the training recordings. Thank you.

### 13. Reproduce

The final assembly: two bundle adjustments, the position average, the orientation ensemble of four runs, the average of three ORB-SLAM3 runs, the agreement gate at 2 millimetres, and the submission builder. ORB-SLAM3 stereo comes from Laura’s runner in WSL.
