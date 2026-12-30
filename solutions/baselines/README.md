# Baseline policies

The policies RAX and ASPIRE froze, as they were evaluated, one directory per
task: `<method>/<setting>/<task>/`. Written by
`python -m cam_baselines.export_solutions`; `index.json` lists every arm.

A study is run evidence -- the ledger, the transcripts, the development logs --
and it lives on the run filesystem. These are the part of it a reader needs: an
ASPIRE policy is one `program.py`, a RAX policy is the bundle it submitted, and
together they are 31 MB against a study tree's terabytes.

Each task directory holds the policy and a `manifest.json` recording

- `files`: every exported file with its sha256,
- `submission_digest`: the digest the held-out episodes were admitted against,
  which is what ties these bytes to the scores,
- `study` and `scored_in`: the preparation the policy was developed in and the
  one its episodes were scored in. They differ where a host repair re-prepared
  an arm to re-run its held-out episodes,
- `held_out`: successes over scored episodes for that task, and the counted
  development attempts it spent,
- `complete` and `missing`.

## Policies that are missing files

`complete: false` means the bundle recorded a file that is not here. Every such
file is a `.npy`, `.npz` or `.png` **array asset that a cleanup pass deleted
after the policy had been evaluated**: a retention sweep matched episode-media
extensions inside RAX's bundle store, where a policy is free to keep an array
beside its code. 273 files across 12 RAX studies. The scores are unaffected --
every episode ran and was scored before the sweep, against the digest recorded
above -- but those policies cannot be re-run exactly as evaluated, and at least
one reads its lost array while driving (`BinFill` loads `front_ref_rows.npy` to
tell its front camera from a flipped one). ASPIRE is a single Python file per
task and lost nothing.

The full account, per study, task and bundle, is archived with the run
artifacts under
`archive/infrastructure/20261230T1330Z_bundle-media-pruning-loss/`.

## What is not here

Development transcripts, conversation state, attempt ledgers and episode
recordings stay with the run artifacts. So do the intermediate candidates of an
adaptation: those are kept per counted attempt under each study's
`development/<task>/candidates/`, for reading a k-attempt policy off by
position.
