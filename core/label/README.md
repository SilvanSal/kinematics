# Points: human answers for gloves and joints

Start: `.venv\Scripts\python -m core.label` (or double-click `core\label\start.cmd`), then http://127.0.0.1:8770.
`?` in the tool shows all keys. Answers are saved after every click; stop and go on whenever you like.

| file | job |
|---|---|
| `server.py`, `page.html` | the tool |
| `choose.py` | picks frames, keeps test and training apart, writes packages |
| `store.py` | saves and loads answers: `load("train")`, `load("test")` |
| `clips.py` | saved results of SAM, YOLO, own network and 3D fit for a clip |
| `report.py` | `python -m core.label.report`: human repeat error, error of every method on the test set |

New clip (needs `out/<clip>/video.mp4` and `cache_tracks.pkl`):
`python -m core.label.choose <clip> --names "A;B" --look "red shorts;black shorts" --test 10 --train 20`
(`--tracks "10;9,948"` if the two fighters are not known yet, `--whole test` for a fight that is only for testing).
The same command later, without names, adds another package of new frames. Restart the tool afterwards.

## What to click
Glove: middle of the whole glove without the cuff. Wrist: where the hand bends, under the end of the glove. Elbow: middle of the joint.
Right and left are the boxer's own. Blurred glove: middle of the blur.

## Folder data/points
- `clips.json` per clip: fight, fighters (order A, B; tracks), `use` (part of the clip that is a fight), `test` stretches [first, last
  frame], `slow` (slow motion factor), `margin` (frames kept free on both sides: half a second of real time). Never move a test stretch once training answers exist.
- `packages/NNN.json`: the chosen frames in working order, why each was chosen, and for training our suggestion. Only new files are added.
- `test/<clip>.json`, `train/<clip>.json`: the answers. `history/*.jsonl`: every single save, only ever appended.
- `backup/<time>/`: copy at every start of the tool if something changed; the newest 40 are kept.

One answered frame (`frames["<clip>:<frame>"]`; the repeat of a test frame ends in `:2`):

    frame, pass (1, or 2 = repeat), status (open, done, skipped), seconds (working time, breaks cut at 20 s), saved, tool, rev
    suggestions_shown      our guess was on the screen at least once
    fighters[A, B].points.<r|l>_<fist|wrist|elbow|shoulder|knee|ankle>:
        state   seen | hidden (uv = a guess, or no uv) | outside (not in the picture) | unknown (can't tell)
        uv      original picture pixels; the middle of the top left pixel is (0, 0), as in OpenCV
        time (UTC), ms since the step before, zoom, suggested (accepted | moved; only if a guess was on the screen for this point)
    fighters[A, B].arms.<r|l>:  bend bent|half|straight   side front|behind|free   touch none|guard|head|body
`fist` is the glove, as in `core.body.NAMES`. A question that was left out is missing.

## Rules
Test answers are for measuring only: never for training, tuning or choosing between versions again and again. Test frames show no guess, and
the server refuses a test answer that claims one was shown. `load("train")` stops if a frame lies in or near a test stretch.
Today both sets come from the same three fights; only a whole new fight (`--whole test`) shows how well things carry over.
