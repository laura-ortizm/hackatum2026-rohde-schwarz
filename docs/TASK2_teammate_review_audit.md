# Task 2: teammate's review of the brief, and our verification (28–29 Nov 2026)

Original: Claude doc https://claude.ai/artifact/Kgd4fXih1mooHz5f5n7QZ8 (shared as a link; pasted into the session because it was not shared with this account).

Outcome: its suggestions were adopted in the final pitch (DrySight, see docs/TASK2_RESEARCH.md and pitch/task2_deck/): lead with water inside buildings, differentiate from Walabot, show the Task 1 tracking as the enabler; avalanche/snow kept as a platform extension; corrosion under insulation (CUI) dropped.

---

## 1. The teammate's review (as pasted)

### Task 2 brief: review and new ideas (underwater, mountains)

*28 nov 2026 · @Someone*

#### Overview of the brief

The team's Task 2 brief compares four uses for a portable radar + camera and proposes A as the lead and B as the backup. It also has a frequency map, the jury points (15 · 15 · 10 · 10) and sources.

| Option | Idea | Verdict in the brief |
|---|---|---|
| A | Handheld check of repaired car bumpers: does the 77 GHz car radar still see through the paint? | Lead: most original; R&S already sells a stationary version (QAR50) |
| B | Water leaks inside walls and floors | Backup: works with today's 3–10 GHz prototype |
| C | Medicine: wounds under dressings, body shape through clothes | Strong story, slow business (approval, evidence) |
| D | Glass-fibre composites: wind-turbine blades, boat hulls | Industrial niche |

#### What to add or change

The brief is solid; five changes would make the pitch stronger.

1. Make the A vs B decision explicit. A's core check needs 77 GHz hardware that does not exist yet; phase 1 at 3–10 GHz only screens for damaged brackets. The jury will ask "can you do this today?". Either pitch B as the lead (works now) with A as the vision, or present A with a very clear phase-1 demo.
2. Add the missing competitor check for B. Walabot DIY is a consumer RF wall scanner that already finds studs, water pipes and wiring, sees about 4 inches into a surface and launched at $199. B's differentiator has to be leak and moisture mapping over a whole wall (camera stitching, insurer report), not "seeing pipes".
3. Show the Task 1 result as the enabler. "Our tracking (~1.8 mm) is already enough for the 3–10 GHz prototype" is a strong link; put it on a slide, ideally as a short demo.
4. One slide on sensor roles. The jury scores the sensor configuration separately: what the radar sees, what the camera does (pose, stitching, photo report), what the IMU adds.
5. Business numbers in one place. Who pays, price, market size and how many customers are scattered across the options today.

#### Idea: underwater

Radar cannot image through water, but the related idea of inspecting insulated equipment for hidden water is a good alternative to B.

Why not through water. At GHz frequencies, water absorbs radar almost immediately, seawater especially because it conducts. Water's strong signal is exactly why option B finds leaks, and also why radar cannot see under water.

What works instead: corrosion under insulation (CUI). Pipes in refineries and on offshore platforms are wrapped in insulation and metal cladding. CUI is one of the major causes of pipeline failure in the oil industry: water gets past the cladding and corrodes the pipe, and removing the insulation to inspect is expensive and slow. Researchers have explored microwaves to detect the water in the insulation, the precursor of the corrosion.

- Same physics as B (water is very bright to radar), but an industrial market with high stakes.
- Open question: does the metal cladding outside the insulation block the signal? The research above uses the cladding itself as a waveguide.

#### Idea: mountains (avalanche risk)

Mapping the layers in a snowpack to judge avalanche risk is the most original idea so far, with research behind it and a good fit to the 3–10 GHz prototype.

Today. Guides and avalanche services dig snow pits by hand, one spot at a time, to find weak layers and ice crusts.

Evidence that radar works. A portable 8–18 GHz FMCW radar was compared with snow-pit and SnowMicroPen measurements of snowpack layers. A portable 24 GHz radar was used to detect ice crusts, which matter for avalanche forecasting.

Fit to the device. Dry snow lets radar through well. A handheld radar + camera could sweep a slope instead of probing one pit, with the camera stitching the sweeps into one layer map (the Task 1 tracking again). Pitch line: make every slope readable like a snow pit.

Who pays. Ski resorts' avalanche control, mountain guides, road and rail authorities in the Alps, avalanche warning services.

Risks to check.

- Wet snow absorbs strongly.
- Depth needed: weak layers can sit 1–2 m down.
- Spectrum rules for outdoor use of the device.

#### Recommendation

For something that works today, is original and has a clear story, the mountain/avalanche idea is a serious candidate for the lead. B stays the safe backup; A works best as the long-term vision, and corrosion under insulation is worth one backup slide.

#### Sources

- TumTumSahur Task 2 brief
- Walabot DIY product page (B&H)
- Wall-penetrating handheld radar (ENR)
- Microwave detection of corrosion under insulation (Imperial College)
- Microwave detection of CUI (Johns Manville blog)
- Snow stratigraphy with 8–18 GHz FMCW radar (Boise State / WSL)
- Ice-crust detection with 24 GHz FMCW radar (ISSW 2018)

---

## 2. Our verification of the review

I've checked the review's key claims. **Overall it's good and its five suggestions make sense**, but its two new ideas have gaps it doesn't mention:

## Verification of what it says

| Claim | Check |
|---|---|
| **Walabot DIY** already sees pipes, studs and wires at ~4 inches, at $199 | ✅ Confirmed (~10 cm; $199 at launch, ~$210 today). Option B has to differentiate itself with **moisture maps of a whole wall + an insurer report**, not "seeing pipes". The review is right |
| **CUI (corrosion under insulation)** with microwaves (Imperial College) | ✅ The research exists. ❌ **But it doesn't fit our handheld.** The **metal cladding blocks** the radar from outside; the Imperial method works by injecting microwaves **inside**, using the cladding and the pipe as a coaxial waveguide. That's a different sensor, not an imaging radar + camera. This answers the review's open question: the cladding blocks the signal |
| **Snow radar for layers** | ✅ Solid. A portable 8–18 GHz FMCW radar was compared with snow pits and SnowMicroPen (Marshall et al., 2007): it follows layers along profiles and detects ice crusts and even **0.2–0.4 mm hard crusts**. There are also 24 GHz radars (80 % of interfaces detected, ~3 cm error). The specific ISSW 2018 paper I couldn't confirm |

## The avalanche idea: what the review leaves out
The physics works: **dry snow** is very transparent at 3–10 GHz (εr ≈ 1.5, low loss), and 7 GHz of bandwidth gives ~1.8 cm of resolution in snow, similar to the research radars. It's the most original idea. But it has **three gaps**:
1. **Tracking on snow:** our camera-based tracking (Task 1) needs **texture**, and fresh snow or flat light hardly has any. It would rely on the IMU plus GNSS, and the camera loses weight in the "sensor config" criterion. On the other hand, profiles along a slope only need cm-level positions, not mm.
2. **The radar shows where the layers are, not how weak they are.** Avalanche danger depends on how well a layer bonds, which needs stability tests. "Make every slope readable like a snow pit" overclaims. More honest: **"map where the layers are across the whole slope, so you know where to dig"**. The spatial variability that a single pit misses is real value.
3. **The business is small:** avalanche services, ski resorts, guides and road/rail authorities, mostly public budgets. Outdoor use also falls under different spectrum rules (probably the ground-penetrating radar category).

## How I'd see the decision now
The prototype is 3–10 GHz and the jury will ask *"can you do this today?"*:

| | Works today | Business | Sensors (radar + camera) | Originality |
|---|---|---|---|---|
| **B water leaks** | ✅ | **Strong** (€4.9 bn) | **Both essential** (stitching, report) | Medium (Walabot exists) |
| **Avalanches** | ✅ | Small | Radar great; **camera weak on snow** | **Very high** |
| **A cars (77 GHz)** | ❌ Phase 1 only | Strong | Excellent | High |

My suggestion: **B as the lead** (sharply differentiated from Walabot), **A as the vision** (the same platform at 77 GHz), and **avalanches as the "wow" slide** about what else the platform can do. If the team prefers maximum originality, avalanches as the lead is defensible, but you'd have to answer the two gaps (tracking on snow, layers ≠ stability) before the jury raises them.

I agree with the review's other suggestions: put the Task 1 result on a slide as the enabler, add one slide on sensor roles, and put the business numbers in one place.

Shall I update the team page (the brief) with all of this: Walabot, CUI ruled out, avalanches with their caveats, and the new decision table?

Sources:
- [Snow stratigraphy with FMCW radar (Boise State)](https://experts.boisestate.edu/en/publications/snow-stratigraphy-measurements-with-high-frequency-fmcw-radar-com/) · [ISSW: FMCW radar vs other snow instruments](https://arc.lib.montana.edu/snow-science/item/1053) · [24 GHz FMCW radar for snowpack and ice (Sensors 2020)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7412166/) · [ISSW 2023 P3.35](https://arc.lib.montana.edu/snow-science/objects/ISSW2023_P3.35.pdf) · [ISSW P-8042](https://arc.lib.montana.edu/snow-science/objects/P__8042.pdf)
- [Walabot DIY (B&H)](https://www.bhphotovideo.com/c/product/1316577-REG/vayyar_dy15bdus01_walabot_diy.html) · [Walabot wall scanner technology](https://walabot.com/wall-scanner-technology) · [Walabot DIY review (The Gadgeteer)](https://the-gadgeteer.com/2016/11/15/walabot-diy-review/) · [Walabot review (Engineer Fix)](https://engineerfix.com/walabot-review-is-this-wall-scanner-worth-it/) · [Wall-penetrating handheld radar (ENR)](https://www.enr.com/articles/40737-wall-penetrating-handheld-radar-opens-new-possibilities)
- [Imperial College: microwave detection of CUI](https://www.imperial.ac.uk/non-destructive-evaluation/research/monitoring/archived-projects/microwave-detection-of-corrosion-under-insulation/) · [RCNDE case study](https://rcnde.ac.uk/case-studies-section/use-of-microwaves-for-the-detection-of-corrosion-under-insulation-cui) · [Microwave horn CUI patent](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10401278)
