# Task 2 – Research: a business case beyond security screening (TumTumSahur)

The device: a **handheld mm-wave imaging radar** + **stereo camera + IMU** that tracks the device's pose (our Task 1).
With the pose, many small radar shots combine into one synthetic-aperture image. What the radar can do: see through
non-metallic covers (plastic, paint, dry textiles, cardboard, glass fibre, foam); it stops at metal and penetrates
water-rich tissue (skin) only very shallowly. What the camera adds: pose, 3D surface, photo documentation, AR overlay.

Selection criteria for ~40 brainstormed uses: (1) the physics works in the available bands (R&S: 70–80 GHz QPS 201,
3–10 GHz QPS Walk), (2) radar AND camera are both essential, (3) someone pays because it is **portable** (the object
cannot come to a stationary scanner).

This version was double-checked against sources and by an independent review acting as a sceptical RF engineer and
jury member; its corrections are included. Business-model prices are our assumptions and marked as such.

**Confirmed by the organisers (Discord, 28 Nov, 22:39):** the handheld prototype shown is a **pulse system sending
broadband pulses between ~3 and 10 GHz**. Option A below needs a 76–81 GHz version; option B (water leaks) works with
the prototype as it is. At 3–10 GHz, λ/4 ≈ 1.2 cm at 6.5 GHz, so our Task 1 tracking (~1.8 mm) already exceeds what the
current prototype needs.

---

## ✅ FINAL PITCH (29 Nov): "DrySight" — moisture maps inside walls for water-damage claims

Deck: `pitch/task2_deck/` (published as a Slides artifact; PDF in `submissions/task2/`), script in
`pitch/task2_deck/speaker_notes.md`. Reviewed twice by an independent review acting as a sceptical R&S radar engineer
and insurance expert; all its must-fix points are applied. Option A ("QAR to go", bumpers at 76–81 GHz) and snow layers are now **appendix / platform
extensions**, not the lead.

**Why this lead:** it works with the organisers' 3–10 GHz pulse prototype as it is; our Task 1 tracking is the enabler
(pose → coherent synthetic aperture); payers are clear (insurers) and users are professionals (restoration firms).

**Facts used (checked):**
- €4.9 bn tap-water claims expenditure of German building insurers in 2024, a record, > 2× ten years earlier
  ([Finanztip, GDV figures](https://www.finanztip.de/presse/leitungswasserschaeden-steigen-stark-und-verteuern-die-wohngebaeudeversicherung-massiv/)).
- > 1 million tap-water claims a year ([cash-online, GDV](https://www.cash-online.de/a/mehr-als-eine-million-leitungswasserschaeden-pro-jahr-warum-aeltere-gebaeude-das-groesste-risiko-tragen-723101/)).
- 2019 cost illustration: €600–1,000 drying vs €3,000 average tap-water claim
  ([Wohnungswirtschaft heute, p. 7](https://wohnungswirtschaft-heute.de/wp-content/uploads/2022/09/Leitungswasserschaeden-Trocknung-notwendig-oder-kostentreiber.pdf)).
  Do NOT say "⅓ of all claim cost" (the source does not support it for all claims).
- Leak detection €100–500, drying €500–2,000 per job (published estimates, [Dr. Klein](https://www.drklein.de/wasserschadensanierung.html)).
- Lab feasibility: NIST UWB synthetic-aperture moisture imaging near 5 GHz
  ([PDF](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=101195)); ORNL 10–15 GHz radar, within 3 % of a meter on wood
  samples ([ORNL](https://www.ornl.gov/news/nondestructive-microwave-radar-finds-moisture-hiding-inside-buildings-walls)).
- Competition: professional microwave meters already measure below the surface and build grid maps with software
  ([hf sensor MOIST 350 B](https://restoresolutions.com.au/content/docs/hf-sensor/hfsensor-moist350b-datasheet.pdf),
  [Trotec T610](https://de.trotec.com/fileadmin/downloads/Messgeraete/Feuchte/T610/TRT-BA-T610-TC-002-EN.pdf));
  Walabot DIY 2 (~$200, up to ~10 cm advertised, live view) ([page](https://walabot.com/pages/walabot-diy-2)); thermal cameras;
  acoustic / tracer gas. **Our differentiator: every reading knows where it was taken** (continuous free-hand registration,
  repeat-visit alignment with wall markers, automatic dated documentation), not "the first moisture map".
- Radio: [ETSI EN 302 065-4-1 V2.2.1 (2025)](https://www.etsi.org/deliver/etsi_en/302000_302099/3020650401/02.02.01_60/en_3020650401v020201p.pdf),
  UWB material sensing below 10.6 GHz; the route requires **contact with the material** → validate a contact-scanning
  design (camera looking across the wall) with R&S. (The older EN 302 435, 2.2–8 GHz, is superseded for this purpose.)

**Evidence we produced:** `code/sar_demo.py` — radar echoes simulated on the real hand-held path of seq01 (601 shots),
point scatterers arranged as a pipe and a wet patch 30 cm away. 3–10 GHz: our tracking correlation 0.993 (peak −0.2 dB),
VO only 0.996 (−0.3 dB), no tracking −0.15 (−20 dB, only range rings). 76–81 GHz single point: ours 0.39 (−9.7 dB), VO
0.42 (−10.1 dB), none −42 dB. Tests pose sensitivity only, not moisture detection (limits listed on the appendix slide).

**Business (hypotheses, to validate in a pilot):** device lease €300/month incl. software + €20 per claim file
(→ €35 per claim all-in at 20 claims/month). Scenarios, not forecasts: ceiling ≈ €35 M/yr if every German claim used it
(1 M × €20 + 1 M/240 devices × €3,600); ≈ €3.5 M/yr at 10 %. Go-to-market: pilot with one insurer and its partner
restoration firms → report format accepted by insurers → restoration networks → other EU markets. Incentive caveat:
shorter drying can cut a restorer's dryer days; their gain must be throughput and fewer disputes.

**Ask to R&S (closing slide):** phase-stable raw data from the 3–10 GHz prototype + one restoration/insurer pilot partner.

---

## ★ Lead idea — "QAR to go": a handheld RF check of car bumpers after repair

### The problem
- Since **July 2024 every new car sold in the EU must have AEB and other assistance systems** (GSR2, Regulation (EU)
  2019/2144). **Many** of these systems use **76–81 GHz radars behind painted plastic bumpers** (not all: some use
  cameras only).
- A bumper repair can degrade that radar: extra or metallic paint and filler can **add loss and detune a cover that the
  OEM optimised for the radar**. OEMs set limits in the radar zone, **specific to model, year and sensor** — e.g. Audi
  ≤ 150 µm of paint in front of the sensors; a Mercedes Sprinter bulletin (MY2014–2018): metallic paint ≤ 15 µm + one
  clear coat, no blending in the radar zone.
- **What body shops can measure today is a proxy.** Paint thickness can be measured (ultrasonic gauges work on plastic),
  but **not the RF properties that matter** — loss, phase and the effect of metallic pigments at 77 GHz — and trade
  sources warn that **a radar that recalibrates "successfully" is not proof that it works properly**.
- Hidden damage behind the bumper cover is **the most common reason for higher-than-expected bumper estimates**. AAA:
  ADAS components are **40.9 % of the cost of an average minor rear collision** ($684 of $1,698).
- Repairs are expensive: in Germany the average motor-liability claim was **~€4,250 in 2024** (+60 % since 2017), and
  workshop rates are **€202/h (body) and €220/h (paint)**. Motor insurers lost **~€5 billion** in 2023–2024 (GDV).

### What they do today
Paint-thickness gauges, following OEM procedures on trust, recalibrating with rigs that cost **$3k–33k**, removing the
bumper to look behind it (€200+/h), or replacing the bumper "to be safe".

### The solution (two modes, honest about what each one gives)
1. **Bumper off the car (usual during a repaint) – quantitative.** A metal reference plate on a reproducible fixture
   behind the cover, in the sensor zone. The handheld measures the plate's echo through the cover and, with a
   **no-cover reference of identical geometry**, time gating of the first plate echo (gap well above the ~3.75 cm range
   resolution) and complex (amplitude + phase) calibration, gives a **calibrated estimate of the two-way transmission and
   its phase homogeneity** over the whole sensor footprint — the quantity R&S also uses to estimate radar angle errors.
   *To be validated against a two-port (both-sides) measurement.* Output: "cover conforms to the validated RF criteria
   for this configuration" — **not** a certificate that the whole radar/ADAS works.
2. **Bumper on the car (insurers, inspection, leasing) – screening.** Reflection imaging compared with untouched zones of
   the same bumper or a model reference, plus a see-through view of **certain geometric anomalies** behind the cover
   (displaced or broken metal brackets, missing parts, sensor position) **to guide disassembly**. Small cracks in foam or
   defects without dielectric contrast may be invisible; false negatives must be measured per defect type.
3. **Report**: photo-registered, pose-tagged, traceable, with uncertainty.

Mode 1 does not save the bumper removal (it needs it); its value is a measurable RF result instead of a proxy. Mode 2 is
where disassembly can be avoided or targeted.

Not a paint-thickness gauge: µm paint layers change the 77 GHz spectrum (thin-film interference, metallic pigments) but
are not resolved as layers (range resolution ~3.75 cm with 4 GHz).

### What each sensor contributes
| Sensor | Contribution |
|---|---|
| 76–81 GHz radar | Sees through paint and the plastic cover; complex transmission/reflection **in the car radar's band** (needs a 76–81 GHz front-end: the QPS 201 covers 70–80 GHz, the QAR50 76–81 GHz); images metal structures behind the cover |
| Stereo camera | **Pose** so the shots add up coherently (initial tracking from our Task 1, refined by radar autofocus); 3D shape of the bumper; recognises the model to load the sensor-zone template; photo for the report; AR overlay |
| IMU | Robust tracking during fast hand motion (Task 1: the IMU roughly halved our error in the fast sequence) |

### Who pays, and why portable
| Customer | Why they pay |
|---|---|
| Body shops / OEM-certified repairers | A measured RF result after repainting instead of a proxy; liability for ADAS after their repair; documentation for the OEM and insurer |
| Insurers and claim assessors | Screening of hidden damage to target disassembly; evidence in disputed claims |
| Periodic inspection bodies | The **EU Roadworthiness Package proposal (COM(2025) 179/180)** says today's inspection rules are not adapted to ADAS; the inspection association CITA has long asked for ADAS functionality checks |
| Leasing returns, fleets, used-car remarketing | Screening for hidden damage at hand-over |

Portable because the car (or its removed bumper) is in the workshop — it does not go to a production-line test stand.

**Competition to address in the pitch:** with the cover removed, a compact two-sided fixture (a "mini QAR") could
measure transmission directly. Our differentiators: full-footprint imaging with phase homogeneity, the same device also
screens bumpers on the car (mode 2), and automatic documentation.

### Why Rohde & Schwarz
R&S already sells the **R&S QAR50**, a 76–81 GHz radome and bumper tester with microwave imaging, for **R&D and
end-of-line production**: a benchtop system for samples up to 30 × 50 cm, with antenna clusters on **both sides** of the
part — it cannot measure a bumper mounted on a car. The handheld takes this measurement **from the production line to
the workshop**: *from the gate to the hand*. In our search we found **no** portable radome tester for body shops; a radar
patent explicitly notes that body shops will need "radar touch-up" checks but cannot afford assembly-line equipment.

### Feasibility double-check
| Question | Answer | Status |
|---|---|---|
| Is the cover transparent? | PP (εr ≈ 2.3, tan δ ≈ 0.0005, illustrative values): ~0.03 dB volume absorption two-way through 3 mm, but each air–PP interface reflects ~4 % of the power, so an untuned sheet can lose up to ~0.7 dB one way by interference. OEMs tune thickness for the radar; repainting can detune it | ✅ by design, ⚠️ paint |
| Lateral resolution | **Depends on the acquisition geometry** (SAR: δx ≈ λR / 2L); λ/2 ≈ 2 mm is only the limit for a large aperture. Millimetre target to be demonstrated | ⚠️ |
| Depth resolution | c/2B in air: 3.75 cm (4 GHz), 1.5 cm (10 GHz). Nominal, not localisation accuracy | ✅ stated correctly |
| Pose accuracy | The organisers quote λ/4 ≈ 1 mm. For sharp coherent focusing the **relative** radial error must be smaller still: two-way phase 4πΔR/λ → λ/16 ≈ 0.24 mm for 45°. Plan: camera+IMU pose as initial tracking, **radar autofocus** for the residual phase, calibrated camera–IMU–radar extrinsics, phase centre and synchronisation (ΔR ≈ v·Δt) | ⚠️ main technical risk |
| Same band = radar works? | Necessary, not sufficient: transmission depends on frequency, incidence angle and polarisation; side radars look obliquely; phase gradients bias the radar's angle estimate. Measure complex transmission and phase homogeneity at the sensor's angles and polarisation, with sensor/OEM-specific limits | ⚠️ scope of the claim limited |
| Hardware | Needs a 76–81 GHz front-end. The board shown at the challenge is from the QPS Walk (3–10 GHz), which cannot judge 77 GHz paint effects | ⚠️ |
| Spectrum (EU) | 69.8–79.9 and 76.5–80.5 GHz are harmonised for **indoor mm-wave security scanners** (Decision (EU) 2025/105, ETSI EN 303 940-1) — a workshop being indoors does not make an inspection device a security scanner. 76–77 and 77–81 GHz are automotive radar allocations; 75–85 GHz is for level-probing radar (specific use). There is no general "test equipment" exemption. **The commercial regulatory path has to be defined with R&S and the national authority**; pilots under experimental authorisation or shielded operation | ❌ open item |
| Existing portable product? | Not identified in our search (QAR50 benchtop; Keysight portable set-up is an assembly-line engineering build) | ✅ (search-limited) |

**The demo the jury will ask for:** does the estimated loss stay stable when plate distance, operator and angle change,
and does it match a two-sided reference measurement? That experiment is the first milestone.

### Business model (proposal – our assumptions, to be validated)
- Device + subscription (sensor-zone templates, analysis models, report cloud), or a per-report fee.
- Price anchors (facts): body shops already invest **$3k–33k** in ADAS calibration equipment; bumper and paint work costs
  **€202–220/h** in Germany.
- Key hypotheses to validate: OEM acceptance of the RF criteria and access to sensor-specific limits, cost per inspection,
  and the 30–60 s acquisition target (plus set-up, reference and analysis time).
- Go-to-market: OEM-certified body-shop networks → insurers → inspection bodies if ADAS checks enter periodic inspection.

---

## Alternative 1 (exploratory) — Medicine: "look under the dressing, measure through the clothes"
- **Wounds and burns under dressings.** Lifting a dressing is painful, costs time and money, and visual assessment is only
  **~64–76 % accurate (~50 % for inexperienced clinicians)**. Feasibility evidence: **passive** mm-wave imaging tells
  burned from healthy skin through bandages (porcine skin), and an IEEE 2025 radar system (mmSkin) targets wounds under
  gauze. This does not yet show that the proposed active handheld can diagnose wounds: moisture, dressing type and motion
  are confounders.
- **Body surface through clothing, with privacy.** Lymphedema garments are still fitted with a tape measure; 3D scanning
  is ~3× faster (**88 s vs 294 s**) but needs a bare limb. Scoliosis school screening with surface topography struggles
  because **uncovering the whole back is a problem, especially for adolescent girls**. Radar sees the skin surface through
  dry clothing, and the **neutral avatar R&S already uses for privacy** becomes the medical feature. Accuracy for garment
  fitting or scoliosis indices is unproven.
- Physics limits: **dry** textiles and gauze only; wet or exudate-soaked dressings and gels block 77 GHz; skin surface
  only (very shallow penetration).
- Risks: medical-device regulation (MDR), the same spectrum question, and a clinical protocol to define. Separate,
  exploratory track.

## Alternative 2 — Field inspection of glass-fibre composites
- Wind-turbine blades, GFRP-wrapped bridge columns, boat hulls. Glass fibre is a low-loss dielectric: delaminations of
  ~0.2 mm have been **detected by their contrast** (not resolved), and water ingress is detectable; a 30 GHz mm-wave
  imaging system was tested on a 2 MW turbine at 95 m.
- Today: ultrasound with couplant, tap testing, thermography, or scanning frames with encoders. A free-hand scanner with
  camera pose works on rope access without a frame.
- Frequency must match depth and defect: in GFRP (illustrative εr ≈ 4.5, tan δ ≈ 0.015, assumed constant with
  frequency) the two-way volume loss is ~18 dB through 40 mm and ~45 dB through 100 mm at 77 GHz, but ~1.5 / ~4 dB at
  6.5 GHz; published blade work uses 19–30 GHz. Lower bands go deeper with coarser resolution (~2 cm range resolution
  for 7 GHz of bandwidth); 77 GHz suits thin shells and near-surface delaminations. Carbon fibre is conductive: no
  penetration.

## Option B — Water leaks inside walls and floors (works with the 3–10 GHz prototype as it is)
- **Idea**: moisture and leak map inside walls and floors, behind plaster, tiles or screed, without opening; the camera
  stitches the sweeps into one large image, overlays it on the wall photo (AR) and produces an insurer report.
- **Why**: tap-water damage cost German home insurers **€4.9 billion in 2024**, a record and more than double ten years
  earlier; it is **over half of all home building insurance claims**; many leaks are slow and unnoticed.
- **Physics**: water εr ≈ 80 vs ~3–8 for dry building materials → strong contrast; 3–10 GHz penetrates plaster, drywall,
  tiles and screed; ~2 cm range resolution (7 GHz bandwidth); pose needed ~1 cm (λ/4) → Task 1 tracking is enough.
- **Sensors**: radar sees water, pipes and cavities inside the wall; camera gives pose (stitching), photo, AR overlay and
  documentation; IMU keeps tracking stable.
- **Today**: point moisture meters, thermal cameras (surface only), acoustic or tracer-gas leak detection, opening walls.
- **Who pays**: insurers and loss adjusters (open one spot instead of tearing out a wall), leak-detection firms and
  plumbers, building surveyors and property managers.
- **Regulation**: an EU category exists: UWB "building material analysis" devices (ETSI EN 302 435, 2.2–8 GHz), for devices
  that radiate directly into the wall (through-wall imaging radar is a separate category).
- **Still to check**: competition (consumer wall scanners exist, not researched), depth in wet or dense materials such as
  concrete, telling water in a pipe from a leak (repeat scans over time).

---

## Wildcards (creative, not researched in depth)
- **Art and heritage**: hidden layers under paintings and wall paintings under plaster (shown at 100–300 GHz; 77 GHz is
  coarser). Small market, great showcase.
- **Returns-fraud desk**: $100 billion of return fraud and abuse per year; the "empty box / box of rocks" is cited by
  65 % of retailers. Radar sees electronics through cardboard, but weighing is a cheap competitor and textiles give little
  contrast → niche for high-value electronics.
- **Authentication of sneakers and luxury goods** by their internal construction. Unverified.

## Rejected after research (shows rigour)
| Idea | Why not |
|---|---|
| Tree decay for arborists | Wood is lossy at 77 GHz; a ground-penetrating-radar study had 85 % false positives; sonic tomography already exists ($8k–15k) |
| Beehive inspection without opening | Honey and brood are water-rich (strong absorption); cheap thermal cameras and in-hive scanners already exist |
| Rebar and pipes in concrete | Needs low GHz (Hilti PS 1000 X-Scan, ~$18k, ±10 mm); 77 GHz does not penetrate concrete |

---

## Suggested pitch storyline (lead idea, 6 slides)
1. **Hook**: "Many new cars in Europe now look through their bumper. After a repaint, nobody measures whether they still can."
2. **Problem and status quo**: GSR2, OEM limits, recalibration ≠ proof, ADAS 41 % of minor-crash cost, €4,250 per claim.
3. **Solution**: the two modes, with a mock-up image of the transmission/phase map and the see-through view.
4. **Sensors**: radar in the car radar's band; camera + IMU pose (our Task 1) refined by radar autofocus; documentation and AR.
5. **Business and R&S fit**: who pays, price anchors, hypotheses; QAR50 → "QAR to go".
6. **Risks and roadmap**: validation demo (stability vs plate distance/operator/angle, two-sided reference), spectrum path,
   OEM acceptance → body shops → insurers → periodic inspection.

## Sources
- R&S QAR50 radome tester: https://www.rohde-schwarz.com/ae/_56279-1208576.html ,
  https://www.rohde-schwarz.com/us/applications/quality-automotive-radome-tester-analyzes-your-radar-integration_56279-675455.html ,
  https://electronicdesign.com/automotive/tester-assesses-automotive-radome-mmwave-transparency
- R&S angular error from QAR50 phase (from the review): https://www.rohde-schwarz.com/us/applications/angular-error-estimation-using-the-rs-qar50-phase-result_56279-1613120.html
- Polymer/paint permittivity and transmission loss: https://www.rohde-schwarz.com/ae/_56279-1233408.html ,
  https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12437132
- Free-space measurement, time gating and normalisation limits (from the review): https://helpfiles.keysight.com/csg/N1500A/Opt.001_Freespace_Measurement_Example.htm
- Body-shop "radar touch-up" need (patent): https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11408993 ;
  Keysight portable assembly-line set-up: https://www.keysight.com/us/en/assets/7018-06239/case-studies/5992-3124.pdf
- Ultrasonic paint thickness on plastic (from the review): https://www.defelsko.com/resources/ultrasonic-paint-thickness-measurement-on-plastic-substrates
- OEM paint limits in radar zones: https://www.mbvans.com/content/dam/mb-vans/us/upfitter/bulletins/sprinter-painting-over-sensors.pdf ,
  https://www.repairerdrivennews.com/2018/07/12/audi-no-plastic-repair-filler-within-25-cm-of-blind-spot-monitors/ ,
  https://www.repairerdrivennews.com/2024/01/25/radar-compliant-paint-refinishing-more-than-cosmetic-job-as-vehicle-technology-advances/ ,
  https://www.autobodynews.com/news/adas-we-re-just-painting-a-bumper , https://www.diva-portal.org/smash/get/diva2:1136102/FULLTEXT01.pdf
- AAA, ADAS share of repair cost: https://newsroom.aaa.com/2023/12/fixing-advanced-vehicle-systems-makes-up-over-one-third-of-repair-costs-following-a-crash/
- Hidden damage behind bumper covers: https://www.ottofixit.com/insights/bumper-repair-cost-2026 , https://breaautobody.com/bumper-repair-cost-2026-guide-real-prices-parts-adas-ways-to-save/
- GSR2: https://www.thatcham.org/thatcham-research-explains-new-eu-vehicle-safety-regulation-and-what-it-means-for-uk-drivers/ ,
  https://www.rac.co.uk/drive/advice/road-safety/what-is-gsr2-important-eu-car-safety-features-explained/ ,
  https://single-market-economy.ec.europa.eu/sectors/automotive-industry/vehicle-safety-and-automatedconnected-vehicles_en (from the review)
- EU Roadworthiness Package: https://ec.europa.eu/commission/presscorner/api/files/document/print/en/qanda_25_1084/QANDA_25_1084_EN.pdf ,
  https://secure.ipex.eu/IPEXL-WEB/download/file/082d2908966551cc01966700210d03d2 , https://citainsp.org/wp-content/uploads/2021/10/Review-of-the-Roadworthiness-Package-CITAs-input-7-July-2021.pdf
- GDV repair costs: https://www.teltarif.de/en/auto-kfz-versicherung-reparatur-werkstatt-preise-gdv/news/107228.html ,
  https://www.marketscreener.com/news/insurers-car-repairs-now-cost-over-200-euros-per-hour-ce7d5bd9db8aff22 ,
  https://www.marketscreener.com/quote/stock/WUSTENROT-WURTTEMBERGISCH-436808/news/GDV-Motor-insurers-also-threatened-with-billions-in-losses-in-2024-46403556/
- ADAS calibration equipment prices: https://www.bestbuyautoequipment.com/adas-calibration-equipment-buying-guide-2026/ , https://www.motor.com/2026/07/adas-calibration-cost-barrier/
- Spectrum: ETSI EN 303 940-1: https://etsi.org/deliver/etsi_en/303900_303999/30394001/01.01.01_60/en_30394001v010101p.pdf ;
  Decision (EU) 2025/105 (from the review): https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32025D0105 ;
  ECC news on mm-wave security scanners: https://apps.cept.org/eccnews/aug-2022/ecc_develops_technical_proposals_for_new_innovative_millimetre_wave_security_scanners.html ;
  ERC Recommendation 70-03: https://docdb.cept.org/download/4635 ; ITU-R M.1452 (from the review): https://www.itu.int/dms_pubrec/itu-r/rec/m/R-REC-M.1452-2-201205-I%21%21PDF-E.pdf ;
  Radio Equipment Directive 2014/53/EU (from the review): https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32014L0053
- R&S QPS 70–80 GHz: https://rohde-schwarz.com/cz/_56279-609176.html
- Wounds under dressings: https://pmc.ncbi.nlm.nih.gov/articles/PMC9003280/ , https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6651191/ ,
  https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7038763/ , https://ieeexplore.ieee.org/abstract/document/10934061
- Lymphedema measurement: https://mhealth.jmir.org/2026/1/e77935 , https://pubmed.ncbi.nlm.nih.gov/40558463/
- Scoliosis screening: https://scoliosisjournal.biomedcentral.com/articles/10.1186/1748-7161-7-9 , https://www.mdpi.com/1424-8220/23/20/8485
- Composites: https://scispace.com/pdf/radar-imaging-system-for-in-service-wind-turbine-blades-37qhtidq78.pdf ,
  https://journals.sagepub.com/doi/10.1177/096369351602500401 , https://www.sbir.gov/sbirsearch/detail/373428 ,
  https://faculty.uml.edu/tzuyang_yu/documents/2006_DETECTINGDETERIORATIONBEHINDGFRPWRAPSTRENGTHNINGOFBRIDGECOLUMNS.pdf
- Heritage: https://link.springer.com/content/pdf/10.1007%2Fs10762-016-0311-8.pdf
- Returns fraud: https://chainstoreage.com/losses-return-fraud-and-abuse-exceed-100-billion , https://www.foxbusiness.com/lifestyle/empty-boxes-missing-parts-shoppers-exploiting-retail-return-policies
- Tree decay: https://www.researchgate.net/publication/328469959_Reliability_of_acoustic_tomography_and_ground-penetrating_radar_for_tree_decay_detection ,
  https://www.plantref.org/care/best-tree-assessment-tools-resistographs-tomographs-and-drones-compared
- Beehives: https://agrifutures.com.au/news/thermal-cameras-take-beekeepers-to-the-heart-of-the-hive/
- Hilti PS 1000: https://www.hilti.com/measuring-systems/detection-systems/r6436760 , https://www.jlconline.com/tools/hand-tools/hilti-ps-1000-x-scan-ground-penetrating-radar-system_o
- Water damage (GDV via Finanztip): https://www.finanztip.de/presse/leitungswasserschaeden-steigen-stark-und-verteuern-die-wohngebaeudeversicherung-massiv/
- UWB building material analysis: https://www.etsi.org/deliver/etsi_en/302400_302499/30243502/01.02.01_60/en_30243502v010201p.pdf
