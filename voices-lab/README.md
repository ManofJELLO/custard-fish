# Voices lab

How Custard Fish's own voices were made, what was learned on the way, and what's worth
trying next. Nothing here is part of the app: the scripts are kept as they were run, on one
PC, so that the work can be picked up again. What the app ships is `crates/fsc-audio/voices`,
and `docs/DEVELOPING.md` ("Supertonic's voices") describes that.

The branch is `voices`. Recordings, real people's voice files and trained steps aren't in
git: they're on the author's PC, in `~/.local/share/custard-fish-voices` (kept) and
`~/.cache/fsc-vctk`, `~/.cache/fsc-aaf` (can be downloaded or made again).

## What a voice is

Supertonic 3 is frozen: its makers released no training code or recordings. A voice is a
small file it reads: 50 rows of 256 numbers for the sound, 8 rows of 16 for the timing, each
row of length 1. A new voice is new numbers, not a new model.

- **It isn't tied to a language.** The language is a tag on the text. F5 keeps its pitch
  (162 to 173 Hz) in six languages; voices from French speakers speak English.
- **No single row is pitch or brightness.** The effect is spread over many. Sums of the ten
  ready voices explain measured pitch, brightness, loudness spread and clearness to 68-88%, but melody only 11%.
- **It only picks what the model knows.** See "Accents".

## Adjusting a voice without recordings

`steer/` (December 2026) solves for the mix of the ten ready voices that has a wanted pitch,
brightness or pace: measure what small steps towards each voice do (`probe.py`), then take the
combination that reaches the target and holds the rest still (`steer.py`).

- "F5 two semitones lower" gave −1.8 on sentences it hadn't seen, the rest nearly still, and
  2.0-2.8 lower in six languages. M5 follows less exactly.
- 0.7% of letters misheard over eight such voices. Melody can't be steered this way.
- It only runs the model, with no training, so it could be written in Rust and be part of the app.

## Making a voice from recordings

| Step | Script | What it does |
|---|---|---|
| 1. Clean | `vctk/clean.py`, `french/prep.py` | Each speaker's steady hiss out, breaths and clicks in pauses silenced, long pauses shortened |
| 2. Recording to latent | `vctk/enc.py`, `french/enc8.py`, `french/enc9.py` | A small network, taught on Supertonic's own speech (both sides known), turns sound into the 144 numbers per 70 ms that Supertonic works with |
| 3. Fit | `vctk/person.py`, `french/fit8.py` | The voice file with which the frozen model best explains those latents: 300 steps, about a minute a person on an RX 9060 XT |
| 4. Average | `vctk/mix.py`, `vctk/ours.py` | A group's mean, women and men apart, each row brought back to length 1 |
| 5. Away from people | `vctk/shape2.py` | A search for changes that move it from every person recorded, holding accent, steadiness and pitch |
| 6. Crisp | `vctk/shape4_head.py`, `vctk/crisp4.py` | See below |
| 7. Pace | `paced()` in `shape4_head.py` | The timing set so that it talks as fast as F5 |
| 8. Check | `vctk/steady3.py`, `vctk/meas.py`, the app's `supertonic_round_trip` | Short phrases without stutter, crispness, letters misheard |

`safe.sh` runs one job at a time with a limit on memory: use it. The graphics card's memory
needs its own limit (`set_per_process_memory_fraction`); a job without one filled the card
and took the desktop down.

### What went wrong once and needn't again

- **Quiet around clips.** Supertonic's own speech has 0.43 s before and 0.53 s after. With
  0.25 s, voices spoke 1.4 times too slowly, and the predicted length didn't show it.
- **Noise in the recordings becomes the voice.** Hiss and breaths come out louder than they went in.
- **Groups differ in sex.** Men's shares differed between accents, and male voices looked
  "Northern". Compare and average women and men apart.
- **Moved too far, a voice stutters** on "Sorry" or "Okay". Whisper tidies that away: listen
  with a phoneme reader (`steady3.py`).
- **Respelling for an accent sounds bad** ("booss" becomes "boost").

## Cleaner and crisper

Our first four voices were muddier than the makers' (heard by the user, then measured with
`vctk/meas.py`). Where it's lost (`vctk/stages.py`, British women):

| | 4-8 kHz | 8-12 kHz | Consonants | Vowels' peaks |
|---|---|---|---|---|
| Recordings, cleaned | −21.4 dB | −25.7 | 10.6 | 7.29 |
| Each person's voice | −23.4 | −28.8 | 8.8 | 7.14 |
| Average of them | −26.5 | −31.6 | 8.6 | 6.57 |
| Makers' voices | −22.2 | −21.8 | 10.2 | 7.93 |

**What works:** add the difference between two groups with the same accent but different
sound quality: the makers' eight American voices less VCTK's Americans, women and men apart
(`QUS`). At 0.6 it's crisper and still the same character (0.86-0.90 alike); at 1.0 crisper
still, but, by ear, less of a character of its own. The app has 0.6 since 0.40.0.

**What doesn't:** mixing in F5 (becomes F5), going further from the average of the ten
voices (more hiss), the makers' 8 steps in place of our 4 (the same), subtracting what the
method loses on ready voices (duller).

## Accents

- **British and American carry** into averages, and "British less American" works as a dial:
  F5 becomes American, F1 British. A difference inside Britain (Northern "bus") doesn't.
- New York / New Jersey can't be told from other American by any measurement tried, but the
  user hears it. An ear beats these rulers.
- **Cameroonian French doesn't carry** (below). The likely reason: a voice file picks from
  the accents the model learned, and that one isn't among them.

## Voices from Cameroonian French speakers (December 2026)

An experiment, not meant for the app. 84 speakers in OpenSLR 57 (Yaoundé part, 16 kHz);
the ten women and ten men with the cleanest recordings were used. `french/lab.py` has the measures:

- **Speech / background / all:** Microsoft's DNSMOS, 1 to 5, a guess at what listeners would say.
- **Accent:** 0 = the makers' voices, 1 = the speakers themselves, from a phoneme reader; rolled r apart.
- **Like them:** likeness to the speaker (CAM++). Two different people are mostly under 0.5.

### Round 1: averages of ten

The accent nearly vanishes: 0.03-0.09, and 1-2% of r's rolled where the speakers roll about
56%. The user, on the English: "like the created french voice trying to copy an american
accent", "someone trying to speak 'proper' and restraining themselves". Some of the original
accent is heard in the French; the woman's voice has more of it. And "a lot of digital noise".

### Round 2: where the noise comes from

| | Background | Speech |
|---|---|---|
| The recordings (four speakers) | 3.66-4.03 | 3.36-3.61 |
| The same, cleaned, then through step 2 | 4.11-4.19 | 3.52-3.61 |
| Each person's voice file (20) | 3.55-3.93 | 3.10-3.32 |
| Average of ten, no crispness | 3.57 women, 3.68 men | 3.22, 3.16 |
| F5 fitted again from its own speech | 4.17 | 3.61 |
| Makers' voices | 4.20-4.22 | 3.65-3.72 |

So it's **the fit (step 3)**, not the cleaning, step 2 or the averaging, and only with real
recordings: a voice file fitted to Supertonic's own speech is clean. The likely reason: the
fit bends the voice file to explain things about a real recording that the model has no
clean way to say.

What was tried against it (two people, a woman / a man):

| | Background | Accent | Like them |
|---|---|---|---|
| As it was | 3.74 / 3.58 | 0.57 / 0.26 | 0.87 / 0.87 |
| **The user's idea**: the voice's own speech, cleaned, fitted again (`own8`) | 3.62 / 3.68 | 0.46 / 0.28 | 0.81 / 0.84 |
| The same through a step 2 that hears past noise (`own9`) | 3.80 / 3.77 | 0.43 / 0.36 | 0.82 / 0.86 |
| Recordings through that step 2 (`9`) | 3.35 / 3.52 | 0.44 / 0.15 | 0.86 / 0.89 |
| A fit with less freedom (`rank 12`) | 3.73 / 3.65 | 0.35 / 0.16 | 0.85 / 0.86 |
| Kept near the common voice (`pull .3`) | 3.20 / 3.41 | 0.18 / 0.01 | 0.77 / 0.71 |
| 60% of the way from the common voice (`shrunk 0.6`) | 4.15 / 4.16 | 0.04 / 0.08 | 0.73 / 0.71 |
| **The room's mark taken out, and crispness 0.6** | 3.99 / 4.00 | 0.38 / 0.28 | 0.88 / 0.86 |

**The room's mark** (`french/unroom.py`): six ready voices speak; their speech is fitted once
clean and once after noise, echo and our own cleaning. The difference is alike across voices
(0.55-0.65), so its average is what a bad recording does to a voice file. Taking 0.7 of it out
helps, though the two people's files don't measurably contain it (0.03, −0.05): it may work as a
general push towards clean speech, as the crispness does. 1.4 gains nothing clear. These are
single runs on a few sentences: differences under about 0.1 mean little, and the ear decides.

The app's own four voices score 4.21-4.23 already, like the makers', and the mark taken out of
them changes nothing (at most 0.03).

### Round 2: similar speakers

Theory (the user's): the more the speakers differ in pitch and pace, the more muted their
average. `french/simil.py` picks the four most alike of each sex.

| | Background | Accent | Vowels' peaks |
|---|---|---|---|
| Four similar women | 3.62 | 0.08 | 5.98 |
| Any four women, three draws | 3.56-3.73 | 0.07-0.12 | 5.66-5.94 |
| Four similar men | 3.57 | 0.04 | 7.57 |
| Any four men, three draws | 3.61-3.66 | 0.02-0.09 | 6.23-7.40 |

Vowels are slightly less blurred, by little more than chance; the accent doesn't come back,
because each of those people's own voice files has lost most of it already (0.04-0.23).
With the room's mark out and crispness, the similar women reach 4.10 and the men 4.03.

### Round 2: one person

The most accent a voice file kept: 0.57 (the woman above). The other 19 kept 0.03-0.37, where
the four speakers measured themselves are at 0.76-1.15. So averaging isn't what loses most of it. The likely reason, not proven: **the
model never learned to say it**.
One person's voice is recognisably theirs (0.75-0.90), so it's for listening only.

The user on these samples: better, "but there is still significant high pitch scratching",
which the app's voices don't have. They were right, see the next section: **DNSMOS listens up to
8 kHz only**, so the background scores in the tables above miss it.

## The scratching, and voices from around the world (29 December 2026)

The user's direction: voices from different parts of the world rather than mostly English
speakers. Some accent is lost, but a voice keeps something of its native language. They're
**named by language only** (US English, British English, French), never by region.

**The scratching** is streaks at 8 to 12 kHz in the pauses (`french/pauses.py`: the share of the
pauses in which that band is louder than −60 dB under the speech):

| | Pauses with scratches |
|---|---|
| F5, M5, the app's own voices | 0-2% |
| Round 1's averages | 89% |
| Round 2's, "noise removed" | 27-59% |
| Through the "step that hears past noise" (`enc9`) | 94-96% |
| Recordings turned to latents and back (`enc8`) | 58% |

It's in the voices, not in how the samples are played or stored. 16 kHz recordings hold nothing
over 8 kHz, so step 2 makes the treble up; in speech it does that well, in near-silence it
made streaks, and the fit then made them louder. VCTK's 48 kHz recordings don't have the
problem, so the app's voices don't either.

**The cure** is `french/enc10.py`: 3,000 more rounds for step 2 in which treble over a quiet moment
costs. Recordings through it: 77% to 0-1%. A person's voice fitted from them: 59% to 3%, with
better DNSMOS background too (3.58 to 3.85), and the accent as before. Pasting Supertonic's own silence
into the pauses instead is worse (23-45%).

**Six voices** (`world/`, a woman and a man each):

| Recordings | Licence | People averaged |
|---|---|---|
| Cameroonian French: OpenSLR 57 | Apache 2.0 | 10 women, 10 men |
| Korean: Zeroth, OpenSLR 40 | CC BY 4.0 | 10 women, 10 men of 105 |
| Arabic, Egypt: FLEURS `ar_eg` | CC BY 4.0 | 10 women of 28, 6 men of 7 |

FLEURS doesn't name its speakers: `people.py` groups clips by voice. Its Japanese has one man,
too few for an average, hence Korean. Tunisian Arabic (OpenSLR 46, Apache 2.0, 118 speakers)
and FLEURS's Persian, Hebrew and Turkish are there for more.

Order: `wprep` (clean the quietest rooms), `wfit` (a file a person, through `enc10`), `wmake`
(average, crispness 0.6, pace of F5), `wgreedy` (a step away from whoever is nearest, again
and again; the random search in `waway` got stuck), `wsay`, `wear`.

| | Scratches | Background | Nearest person | Two real people of the group |
|---|---|---|---|---|
| Cameroon, woman / man | 1% / 1% | 4.05 / 4.07 | 0.53 / 0.51 | 0.55 / 0.64 |
| Korea, woman / man | 7% / 2% | 3.99 / 4.00 | 0.61 / 0.51 | 0.62 / 0.60 |
| Egypt, woman / man | 7% / 5% | 4.07 / 4.01 | 0.48 / 0.46 | 0.57 / 0.41 |

(Last column: how alike each person and their most alike stranger are, on average. Two of the
Cameroonian men are 0.86 alike, so probably one man recorded twice.) All six are duller than
F5 over 8 kHz (−36 to −47 dB against −26).

Understood by whisper large-v3-turbo (12 short sentences a voice at most, one try each): Korea and Egypt as
well as F5 and M5, in their own language and in English (0-2.4% of letters wrong). **Cameroon at F5's
pace swallows a word now and then** (2.1-2.4% wrong in English, "in five minutes" became "in
minutes"); at 1.25 times the length nothing is lost (0%), since those speakers talk more slowly.
So a voice's pace shouldn't be set to F5's regardless of its people's: F5's pace first, then
slower until nothing is lost.

**The user's verdict on these six: no.** "There is a scratchy noise in all the recordings for
cameroon, korea, and egypt", and none in the app's British woman. The cure above was for the
pauses only, and so were the numbers. Their rule: **"we shouldn't use recordings that don't
have enough fidelity".**

## Only full-quality recordings

All three collections above are 16 kHz and went through the step that makes treble up. In the
voices made from them, "s" stops flat at 7.5 kHz, with a haze between the words. The same method
as for the app's voices (`enc.pt`, nothing cut, nothing made up) on **48 kHz** recordings of Nigerian
English (OpenSLR 70, ten women of 19 and ten men of 12), `CORPUS=nigeria`:

| | "s": 8-14 against 4-8 kHz | Scratchy pauses | Background |
|---|---|---|---|
| F5 / M5 | −4 / −9 dB | 3% / 3% | 4.17 / 4.20 |
| The app's British woman / man | 0 / −5 dB | 3% / 3% | 4.21 / 4.21 |
| **Nigerian English, woman / man** | 3 / −4 dB | 4% / 5% | 4.22 / 4.19 |
| Egypt, woman; Korea, man (16 kHz) | −32; −36 dB | 10%; 2% | 4.17; 4.03 |

0-1.1% of letters wrong at F5's pace; nearest person 0.58 and 0.51 (two real people there: 0.61, 0.58).

**The user's verdict: the Nigerian voices "do sound clean".**

**The cut to 16 kHz is enough by itself.** Five British women of VCTK, their good recordings cut to
16 kHz and put through the treble step (`fidelity.py`), "did have scratches" to the user, though
the "s" measure called them fine (−2 dB, against 1 whole). So that measure catches missing treble,
not made-up treble that sounds wrong, and no 16 kHz collection will do, however good.

**The treble step (`enc8`, `enc9`, `enc10`) isn't used on anything any more** (the user, 30 December 2026);
`wfit.py` refuses recordings that stop at 8 kHz.

**Before using a collection:** 44.1 or 48 kHz files, "s" above −15 dB by `nfid.py` (a file can say
48 kHz and hold less), quiet rooms. **Before trusting a voice:** `wfinal.py`'s numbers, a
spectrogram beside the app's voices, and then the user's ear, which beat the numbers twice.

Collections at 48 kHz with many speakers, in languages Supertonic speaks:

| | Licence | |
|---|---|---|
| Nigerian English, OpenSLR 70 | CC BY-SA 4.0 | used above |
| Spanish of Argentina, Chile, Colombia, Peru, Venezuela, Puerto Rico: OpenSLR 61, 71-75 | CC BY-SA 4.0 | same makers, made for speech synthesis; used below |
| Common Voice: Japanese, Arabic and others | CC0 plus conditions on each page, see below | MP3, about a third of the speakers have full treble; no voice made |

**Latin American Spanish** (30 December 2026, `CORPUS=spanish`): 174 speakers, all 48 kHz. `nfid.py 2` picked the
two quietest women and men with full treble of each country (12 women, 10 men; no men from Puerto Rico).

| | "s" | Scratchy pauses | Background | Letters wrong, English / Spanish | Nearest person |
|---|---|---|---|---|---|
| Spanish, woman | 1 dB | 2% | 4.21 | 0 / 0% | 0.53 |
| Spanish, man | −7 dB | 1% | 4.22 | 0 / 1.1% (only "9" for "nueve") | 0.48 |

Stepping away from the nearest person raised the woman's pitch from 194 to 239 Hz; `F` in `made.pt` is
the lower one, nearest person 0.64.

**Volume.** The user heard "volume fluctuations" in these two, and they were right: some sentences swelled
by 4-5 dB from first to last third, where the app's voices fall by about 2. Crispness 0.6 (the same as in the
app's voices) adds to it in Spanish, not in English, and so does the step away from people. No setting
of those two cures it, so `wsearch.py` looks for the group's shares and the crispness together (it
chose 0.36 and 0.38), and `wsteadycheck.py` tests on takes the search never used, mostly with other sentences:

| | Wavers, Spanish / English | Between sentences, Spanish | Worst swell | "s" | Pitch | Nearest person |
|---|---|---|---|---|---|---|
| The app's British woman / man | 0.7 / 0.7; 0.9 / 1.0 dB | 0.6; 0.7 dB | 0.4; −0.5 dB | −1; −4 dB | 192; 121 Hz | |
| Spanish woman, first | 1.8 / 1.3 | 0.8 | 4.4 | 1 | 239 | 0.52 |
| **Spanish woman, steady** | 1.3 / 0.9 | 0.4 | 1.1 | −1 | 212 | 0.55 |
| Spanish man, first | 1.2 / 0.9 | 0.9 | 2.0 | −7 | 127 | 0.47 |
| **Spanish man, steady** | 1.0 / 1.0 | 0.7 | 0.8 | −15 | 118 | 0.54 |
| Nigerian English, woman / man | 1.2 / 1.2; 1.2 / 1.0 | 0.7; 0.9 | 1.5; 1.4 | 3; −6 | 217; 125 | 0.60; 0.55 |

**The steady man is too near one real speaker for the app:** 0.54, where the two most alike of the ten men score 0.50
(mean 0.43). The first man, 0.47, is under that. The women's: 0.63 and 0.54, so 0.55 is ordinary. So the
search was run again for him (`TAG=-b NEAR=.43 W8=4 ESS=-8`): 0.49, "s" −8 dB, wavers 0.8 / 1.1, worst swell 1.6 dB.

**Single people's voice files and voiceprints** (`fits10.pt`, `faces.pt`) of Nigeria, the Spanish set, Cameroon, Korea and
Egypt were deleted on 30 December 2026, at the user's wish, once the blends were done. To change one of these voices,
`wfit.py` makes them again from the recordings, in about a minute a person.

The British and US speakers' files and voiceprints (`people*`, `faces*.pkl`) were deleted the same evening. The crispness
direction was their average, so it was worked back from the kept blends (`wcrisp.py`, the same from all eight to 1e-7) and
is now `qus.pt`; `whead.py` stands in for `vctk/shape4_head.py` and remakes a saved voice exactly (`wtest.py`). The scripts
in `vctk/` that need single people's files don't run until `t_clean.py` has made them again from the recordings.

**In the app since 30 December 2026** (`wpack.py`): Nigerian English and Latin American Spanish, and all eight of our
own in all 31 languages. The app's own output there: 0.8 to 1.5% of letters misheard, volume steady (`wall31.py`).
All voices, the makers' too, said "May I read a file?" as "red", heard as "write" in up to 16 of 40 takes
(`wread2.py`); the app now spells it "reed" (`wread5.py`: none). A voice's timing and crispness made no difference to that.

A sample for judging volume needs one gain for a whole voice (`wsteadysay.py`); `wfinal.py`'s evens out each sentence.
The user's verdict on the steady pair is still to come. Names, by the user: the source voice type
("Nigerian English"), not people's names or numbers.

**Common Voice's conditions** (Mozilla Data Collective, read 30 December 2026). The 28.0 sets: "Do not use
this dataset to clone or imitate any speaker's voice". Southern American English 26.0: no "voice-cloning
systems with this data". The 26.0 sets for Arabic, Brazilian Portuguese, Malaysian and Australian English forbid
only identifying speakers (the English ones also re-hosting). On hold by the user's decision. Our method makes a voice file of each
single speaker before averaging, which comes close to what is forbidden. So read each page first.

Whether ShareAlike reaches a voice file averaged from such recordings isn't clear: to be settled
before one goes into the app, given the planned commercial licence. `openslr.elda.org` downloads
much faster than `www.openslr.org` from here.

## Rules for the app's voices

- No real person's recognisable voice, and nobody's from family or friends: averages, moved
  away from everyone recorded.
- Named by language, not by region.
- Licences: Supertonic 3's model is OpenRAIL-M (its use limits go along with it); VCTK is
  CC BY 4.0 (named in the app's credits); OpenSLR 57 is Apache 2.0; Zeroth and FLEURS are CC BY 4.0 (to be named in the credits if used).
- No recordings and no single person's voice file in git.

## Worth trying next

1. **Teach the model an accent** (the user: "save the thought and idea for an experiment later"). The only way likely to give a real one. Small corrections
   to the model (low rank, as `fast/` does for the 4-step version), taught on accented
   recordings with step 2's latents as the target, together with the part that reads the text. Start
   with OpenSLR 57's 84 speakers. Risks: other languages get worse, the recordings' sound comes along,
   and the app would carry an extra file per accent. First check: do rolled r's appear?
2. **Room's mark, properly.** Learn it from many voices and kinds of room, or fit a person's
   voice and their room at once, and keep only the voice.
3. **Better recordings.** 44.1 kHz and quiet, with a strong accent, would tell the fit's limits from the recordings'.
4. **The accent as a direction.** Average of accented speakers less average of neutral speakers
   of the same language, with the same recording quality, added in steps, as for British.
5. **More voices from other languages**: begun, see above.
   Full-quality recordings only; Asia and the Middle East still need a collection.
6. **More crispness for single voices**, if the user hears the need in daily use.

## Running it again

`~/.cache/fsc-vctk` and `~/.cache/fsc-aaf` hold the corpora and a Python with PyTorch for the graphics card
(`gpu/bin/python`). The scripts expect to sit there, not here, and `steer/` uses
`~/.cache/fsc-vctk/steer`. If the cache is gone: fetch VCTK 0.92 and OpenSLR 57 again,
and take the trained steps and voice files from `~/.local/share/custard-fish-voices`.
`world/` belongs in `~/.cache/fsc-world`. Round 2's order: `prep2`, `where`, `enc9`, `runloop`, `hold`, `unroom`, `listen3`.

## Australian English and Canadian French (30 December 2026)

From Common Voice 26.0 (Mozilla Data Collective), only speakers with 48 kHz, sound to 13 kHz and a quiet room (`cvfid.py`,
`cvpick.py`), then `wprep.py 12`, `wfit.py`, `wmake.py` and `pair.sh`. Checked on takes the search never saw:

| voice | people | nearest person | two most alike people | wavers own / en | worst swell | "s" |
|---|---|---|---|---|---|---|
| Australian woman | 12 | 0.41 | 0.57 | 1.1 / 1.0 | 1.4 dB | -5 |
| Australian man | 12 | 0.40 | 0.52 | 1.1 / 0.9 | 0.1 dB | -7 |
| Canadian woman | 6 | 0.45 | 0.51 | 1.3 / 1.4 | 1.8 dB | -4 |
| Canadian man | 12 | 0.36 | 0.58 | 0.9 / 0.7 | 0.1 dB | -3 |

F5 there: 0.6 to 0.7 / 0.8, 0.7 to 0.8 dB, -3. The Canadian woman is the weakest: few people, the most crispness (0.73) and
the most noise in the pauses (7%, F5 2%). 

**In the app since 30 December 2026:** both Australians, the Canadian man, and an Arabic pair made the same way (5 women, 13
men). Through the app in all 31 languages the first versions of the Canadians and the Australian man slurred short questions
(2.3 to 3.2% of letters wrong, F5 1.5%). `wvary.py` made versions in other paces and crispness and `trial.sh` compared twelve at
a time: 1.15 times F5's length cured both men (1.4, 1.5%). The Canadian woman got clear only at 1.2 to 1.25 times, and then was too
near one person (0.52, the limit was 0.51) or swelled by 3 dB: the user left her out. Single people's files are deleted.

## French, German, Polish and Russian (31 December 2026)

Recordings have to be 44.1 or 48 kHz with sound past 13 kHz and a quiet room, and free for commercial use.

| Language | Recordings | People in the blend | Result |
|---|---|---|---|
| French | Vibravox (CC BY 4.0) | women only | in the app |
| German | HUI, from LibriVox (CC0) | women and men | in the app |
| Polish | PWr AZON (CC BY-SA 4.0) and LibriVox (public domain) | 10 women, 9 men | in the app |
| Russian | LibriVox (public domain) | 9 women, 5 men | in the app |
| Japanese, Korean, Czech | nothing found that fits | | |

- **PWr AZON** names folders, not people. Its 98 folders with read sentences are 19 people by voiceprint (`plwho.py`).
- **LibriVox** in a language without a ready set: `lvreaders.py` lists who reads what (from LibriVox's own book feed), `lvget.py` fetches two parts of each
  reader and leaves out parts read by two people, `lvseg.py` cuts them at the pauses, `fid2.py` measures, `lvtext.py` has whisper write the text down and
  drops what it isn't sure of. One "Russian" reader turned out to be reading French: whisper's low certainty gave it away.
- **Swelling.** The first Russian pair grew louder within a sentence by 1.9 and 2.1 dB at worst; voices approved by ear have 1.4 dB or less. The search only
  punished wavering in general. With a price on the swell itself (`WAVE=.5 SWELL=.3 TAG=-b wsearch.py`) both came to 1.1 dB, and the man also got further
  from any one reader (0.48 to 0.40). Worth using for every new pair.

Letters misheard, the mean of 31 languages through the app's engine, at three paces (`trial.sh`; four voices already in the app: 1.4 to 1.7%):

| | as made | 1.08 | 1.15 |
|---|---|---|---|
| Polish woman | 1.6% | 1.4% | 1.3% |
| Polish man | 1.1% | 1.1% | 1.0% |
| Russian woman, steadier | 1.7% | 1.2% | 1.0% |
| Russian man, steadier | 1.7% | 0.7% | 1.2% |

Hindi is the weak spot of them all (7 to 17%). One run each, so differences of a few tenths say little.

**"Feels weak."** So the user heard the first Russian woman, and nothing measured till then showed it. `firm.py` does: harmonics against the noise between them,
and the share of speech that is voiced, on the same sentences:

| | Harmonics | Voiced |
|---|---|---|
| British, German, French, Polish women, all approved | 13.5 to 15 dB | 72 to 82% |
| First Russian woman | 9 dB | 60% |
| With firmness in the search (`FIRM=.15 SHARP=8 LOW=0 TAG=-c`) | 13.3 dB | 74% |
| And with the dial (`DIAL=1 SWELL=.5 WAVE=.5 TAG=-d`) | 13 dB | 75% |

- No one reader was the cause: nearly all the single voices fitted to her readers came out less firm than the recordings.
- Firmness alone brought the swelling back (1.9 dB). The dial, a direction like the one for crispness, is the mean of five Polish women who came out firm
  less that of three who came out breathy; with it the swell is 1.4 dB. She isn't near any reader (0.39 Russian, 0.41 Polish) but is
  rather like our Polish woman (0.60).
- In 31 languages at 1.15: 0.8% of letters misheard. The user: "sounds better now".
- A search for a woman should have firmness in it from the start.
