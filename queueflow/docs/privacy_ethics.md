# Privacy & Ethics (Handheld / On-site Clips)

## Scope
This project processes real-world video clips for queue analytics (occupancy / inflow / outflow / stagnation).
Handheld capture may include identifiable people.

## Principles
- Data minimization: only collect what is needed for the intended evaluation.
- Purpose limitation: do not reuse clips outside the agreed purpose.
- Least privilege: restrict access to raw video and derived visual artifacts.
- Transparency: ensure appropriate signage/consent where required.

## Recommended defaults (in configs)
- `save_raw_frames: false` (do not export frame images by default)
- `save_preview_video: true` for ROI/line sanity checks; set to `false` in sensitive environments.

## Sharing guidance
- Prefer sharing aggregated outputs (CSV/JSON/MD) over video.
- If a preview MP4 must be shared, confirm policy/approval and consider anonymization (e.g., blurring faces).
- Never commit private clips or exported frames to git.

## Operational checklist
- Validate ROI/entry/exit lines using a short preview (10–15s) only.
- Keep clip durations short (2–5 minutes) unless explicitly needed.
- Remove raw clips from laptops after transferring results, if policy requires.
