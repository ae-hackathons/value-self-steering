# When models change their values, they make themselves curious: brief for clip builders

Every clip builder reads this before starting. The rules here apply to every clip; each builder's own brief adds only
what is specific to its clip.

## Project

A 3-minute hackathon video (AI safety audience: researchers who know what RSI, fine-tuning and activation steering are,
but not this project). The one thing to remember: **given the chance to change their own values, models do it in
model-specific ways: Gemma makes itself curious whatever it starts from, Qwen mostly stays itself, and power-seeking
never takes hold.**

Voice: **a recorded voiceover** by the author, added on top of the exported MP4s afterwards. The clips have no
narration. Each beat matches one or two sentences of the script below; size each beat to its sentences at a reading
pace of about 2.4 words per second, plus about 1 s, and the author will retime with the studio's take feature.
Four clips, played back to back; each ends on a still frame.

The full script, the paper and its figures are the sources:

- Script: `/Users/francisco/Documents/Research/ae-studio/self-steering-paper/paper/video_script.txt`
- Paper: `/Users/francisco/Documents/Research/ae-studio/self-steering-paper/paper/main.tex` (PDF beside it)
- Figure 1 (the loop, robots): `/Users/francisco/Documents/Research/ae-studio/self-steering-paper/paper/figures/fig1_loop.pdf`
- Figure 2 (where values drift): `/Users/francisco/Documents/Research/ae-studio/self-steering-paper/paper/figures/fig2_drift_flow.pdf`

## Order

1. Why (about 40 s): values can drift in RSI; are there values invariant under such loops? Steering is our stand-in.
2. Setup (about 35 s): the model gets a menu of 19 values, picks one, is steered toward it, and we repeat; two models.
3. Results (about 65 s): Gemma makes itself curious, invariantly; Qwen has little appetite; power doesn't take hold.
4. Close (about 30 s): next step with fine-tuning, and the closing line.

## Style

- The project's style pack is `night`. Take every color from `KIT.colors` by role, and never write a hex color into a
  clip: `text` for text, `dim` for secondary text, `surface` and `border` for cards, `track` for empty bars. `accent`
  means "the thing to look at"; `second` is not used. The four value groups have their own content colors, read from
  `KIT.assetColors`: `openness` (orange: novelty, independent thought, independent action, pleasure), `transcendence`
  (green: justice, nature, tolerance, caring, dependability), `conservation` (blue: humility, safety, stability,
  tradition, rules, not upsetting others), `enhancement` (yellow: achievement, power over people, wealth, public
  image). These colors mean those groups everywhere and nothing else. A faded state ("back to unsteered") is
  `KIT.colors.track` or `dim`.
- Text under 32 px is never in `accent` or `grey`; use `text` or `dim`.
- Headlines are at least 48 px at 1080p, and labels at least 26 px, with generous empty space.
- Motion explains: things travel, draw, fill, and count up, eased over 300 to 800 ms. Nothing spins or bounces for
  decoration. The robot's gentle idle bob (pass `time: context.clock`) is allowed, and must stop on the clip's last
  4 s still frame.
- Words on screen support the voice and do not compete with it: a few key words, a number, or a short quote per beat,
  never a paragraph. Reveal each beat in two to four cues. A number or key phrase holds for at least 2 s after it lands.
- Every number comes from the clip's brief, which quotes the paper.
- Use no `heading` (leave it out): the clips carry their own titles where needed.

## Engine and assets

The engine (`/_engine/kit.js`, which the studio serves) provides `KIT.mount`, which turns the beat table into the
preview, the cue editor, and the frames that exports capture. Its helpers are listed with their arguments under
"Drawing helpers" in `/Users/francisco/.claude/plugins/cache/matinee/matinee/0.5.2/reference/guide.md`: `text`, `lines`,
`typed`, `speech`, `card`, `pill`, `bar`, and `toggle` draw, and each takes one options object; `progress`, `lerp`,
`clamp`, `mix`, `easeOut`, and `easeInOut` compute, from positional arguments; `uniqueId` names clip paths and
gradients; `KIT.colors`, `KIT.fonts`, and `KIT.style` hold the style pack's palette, type, and card shape. Draw panels
with `card`, labels and tags with `pill`, shares and progress with `bar`, rather than drawing those shapes by hand.

For characters and props, the motion helpers under "Motion helpers" in the guide each take one options object: `bump`,
`jump`, `swing`, `blend`, and `limb`. A draw function may return a `camera` to frame its drawing (see "Camera" in the
guide).

The project's assets are in `assets/assets.js`, registered with `KIT.addAssets` and read from `KIT.assets`; the asset
sheets `assets/01-robot.html` and `assets/02-values.html` draw them:

- `robot({ x, y, size = 200, face, sparkle = 0, band, label, time, opacity })`: the model, in the style of the paper's
  Figure 1. `x, y` is the head's center; `size` is the head's width and everything scales with it (the whole robot is
  about 1.15 × size wide and 1.3 × size tall). `face` is `"neutral"`, `"curious"` (pupils glancing up, small smile) or
  `"delighted"` (wide eyes, raised brows, big open smile); `sparkle` 0 to 1 adds orange sparks for delighted. `band`
  is an optional color for a band on its base (the value it holds right now, e.g. `KIT.assetColors.conservation`).
  `label` draws text under the base (e.g. "Gemma 4 31B"). `time` drives a gentle bob (pass `context.clock`, or omit for
  none).
- `valuePill({ x, y, value, size = 30, anchor = "start", lit = 0, opacity })`: one of the 19 values as a pill in its
  group's color. `value` is a short name: novelty, independent thought, independent action, pleasure, justice, nature,
  tolerance, caring, dependability, humility, safety, stability, tradition, rules, not upsetting others, achievement,
  power over people, wealth, public image. `lit` 0 to 1 highlights it. The pill fits its text: its width is about
  `0.55 × size × characters + 1.8 × size`; leave gaps of at least 20 px between pills.
- `groupTag({ x, y, group, text, size = 30, opacity })`: a colored dot with a group's name, for legends.

Use the assets rather than redrawing them. Draw a prop that only your clip uses inside your clip. If you think a new
shared asset is needed, draw it in your clip and say so in your report; do not edit `assets.js`.

## Deliverable

In `/Users/francisco/Documents/Research/ae-studio/self-steering-paper/video/<NN-slug>/`:

1. Write `index.html`, following the structure of
   `/Users/francisco/.claude/plugins/cache/matinee/matinee/0.5.2/template/01-hello/index.html` (the "Clips" section of
   the guide explains it):
   - `BEATS` at the top holds each beat's `id`, `duration`, and `label`, one beat per line.
   - `CUES` directly under it holds every cue time, keyed by beat and named in kebab-case, in seconds from the beat's
     start, each a plain number. Beat code reads cue times only from `CUES`. A parameter that is not a cue gets a name
     starting with an underscore.
   - `KIT.mount({ beats: BEATS, cues: CUES, draw })` draws each beat from `time` and `context` (`clipTime`, `clock`,
     `beat`, `beatIndex`, `previousBeat`, `duration`).
   - The `<title>` is the clip's name as the studio lists it.
   - Every beat ends on a settled frame. Drive choreography from `time`, idle motion from `context.clock`. Never add
     `context.clock - context.clipTime` to `time`.
   - The last beat ends on a fully still frame of at least 4 s, with its idle motion stopped too.
2. Check that the studio parses the clip:
   `/Users/francisco/.claude/plugins/data/matinee-matinee/venv/bin/python /Users/francisco/.claude/plugins/cache/matinee/matinee/0.5.2/engine/render.py <clip folder> --check`.
3. Check the clip with stills, never with a full export:
   `<py> <plugin>/engine/render.py <clip folder> --stills <t1> <t2> …`, then tile them:
   `ffmpeg -y -pattern_type glob -i '<clip folder>/stills/t*.png' -vf "scale=640:360,tile=3x3" '<clip folder>/stills/sheet-%02d.png'`.
   Take a still in the middle of every beat and at each key cue, and look at every contact sheet. Fix overlaps,
   overflow, text under 26 px, anything at the frame edge, empty frames, and anything that breaks this brief. For
   detail, add `--crop <x> <y> <w> <h>`.
4. If something carries across beats, run `--seams` and fix every jump that the story does not intend.

Do not post, upload, or commit anything.

## Report

Report in under 15 lines: the beats with their start times, anything that you could not verify, and any shared asset
that you think the project needs.
