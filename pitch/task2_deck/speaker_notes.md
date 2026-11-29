# DrySight: pitch script (Task 2, TumTumSahur)

About 931 words in total, roughly 7.2 minutes at 130 words per minute.

### 1. DRYSIGHT

Water damage is a record cost for German building insurers, and today the wet area inside a wall is pieced together from point readings. DrySight: a handheld radar sees inside the wall, and the stereo camera and IMU, our Task 1 tracking, know where the radar was for every pulse. The image is simulated from a real hand-held path of the challenge data, focused with our own tracking: point scatterers arranged as a pipe and a wet patch 30 cm away, no wall model.

### 2. A record bill

In 2024, tap-water damage cost German building insurers 4.9 billion euros, a record and more than twice the level of ten years earlier. That is about a million claims a year. Drying is a big share: a 2019 cost illustration puts it at 600 to 1,000 euros against 3,000 euros for an average tap-water claim.

### 3. Point by point

A claim runs through four steps: locate the leak, with acoustic or tracer-gas devices or a thermal camera; open tiles, plaster or screed; dry for days or weeks; and verify with point moisture readings written into a drying log. Moisture assessment combines point readings with thermal images, and every repeat visit has to find the same spots again.

### 4. A map of the wall

DrySight does three things. Map: sweep the handheld over the wall and see suspected moisture and the pipe route on the wall photo, to target the opening. Track: repeat scans register to fixed markers on the wall, so the same spot is compared day by day. Document: a dated map with photo, coverage and confirmatory point readings for the insurer’s file. Detection and drying criteria are what the pilot has to validate.

### 5. Radar + pose

Each sensor has one job. The radar, the organisers’ 3 to 10 GHz pulse prototype, sees inside: water has a permittivity of about 60 to 80 against 2 to 8 for dry materials. The stereo camera knows where the radar was for every shot, which is our Task 1 tracking, and gives the photo and 3D shape of the wall. The IMU bridges fast hand motion. Hundreds of shots then add up into one image. For that we need phase-stable raw echoes, shared timestamps and calibrated extrinsics.

### 6. Pose makes the image

What we could test this weekend: a real hand-held path from the training data, 601 frames, and a simulated 3 to 10 GHz radar looking at point scatterers arranged as a pipe and a wet patch 30 cm away. With our Task 1 tracking the image matches the reference-path image, correlation 0.99; without tracking only rings of equal distance remain. It shows pose sensitivity, not moisture detection. Our tracking error, 1.8 mm, sits at the phase budget of the band: a sixteenth of a wavelength is 1.9 mm at 10 GHz, and 0.24 mm at 77 GHz.

### 7. Every reading, placed

Moisture measurement exists. Pin meters measure near the surface; professional microwave meters like the MOIST 350 B or the Trotec T610 measure below the surface and build maps from grids of point readings; thermal cameras see the surface; Walabot-type scanners show studs and pipes live. Our difference: every reading knows where it was taken, continuous free-hand scanning registered to the wall and to the next visit. Lab studies at NIST and Oak Ridge support the physics; we still have to benchmark against professional meters.

### 8. €35 per claim

Restoration firms lease the device and run the scans; insurers get traceable files, and in the pilot we agree how the per-claim fee is reimbursed. Pricing hypothesis: 300 euros per device and month with software, plus 20 euros per claim file, so at 20 claims a month it is 35 euros per claim, all-in. Published estimates are 100 to 500 euros for a leak detection and 500 to 2,000 for drying per job. Shorter drying can cut a restorer’s dryer days, so their gain must be throughput and fewer disputes.

### 9. Pilot first

We start where the payer is: a pilot with one insurer and its partner restoration firms, measuring savings. Then a report format insurers accept as standard, then restoration networks and other EU markets. Germany has about a million tap-water claims a year; at our prices, ten percent of them would be about 3.5 million euros a year. These are scenarios, not forecasts.

### 10. Next: real walls

What we must prove, in order: blinded lab tests on wall samples and a regulatory assessment, then a 50-claim pilot measuring false dry calls, repeatability, scan time and net savings, and a product only if that holds. Risks: a full pipe versus a wet patch, so we compare repeat scans; moisture percent needs per-material calibration; plain walls need markers for tracking; and the EU route for UWB material sensing requires contact with the material, so we validate contact scanning with R&S.

### 11. MAP. TRACK. DOCUMENT.

DrySight: map the water, track the drying, document the result. It builds on what we showed this weekend: precise hand-held tracking that focuses a radar image. Our ask to Rohde and Schwarz: phase-stable raw data from the 3 to 10 GHz prototype, and one restoration and insurer partner for a pilot. Thank you.

### 12. Numbers

Reference numbers for questions. Range resolution is c over 2B. The phase budget of a sixteenth of a wavelength is the one-way radial error that costs 45 degrees of round-trip phase. At 30 cm we are in the near field, so reconstruction uses exact spherical distances; a real wall needs a layered propagation model. The coherent gain is an ideal upper bound that our noise-free simulation does not show.

### 13. Sources

All sources are linked. Market numbers come from GDV figures reported by Finanztip and cash-online; prices are published estimates; feasibility comes from NIST and Oak Ridge lab studies; competitors from manufacturer documents. Prices and market scenarios are our hypotheses.
