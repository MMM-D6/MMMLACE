# Lace Texture Studio

A single-file web app for designing lace textures for CLO3D
(transparent PNG + normal map + opacity/displacement), with CLO DXF
pattern-piece import, a motif library, and a Chinese/English UI.

## Live site
Enable GitHub Pages (Settings → Pages → Deploy from a branch → `main` / `root`).
It will be served at: https://mmm-d6.github.io/LACE/

## Files
- `index.html` — the whole app (open it directly, or serve via Pages)
- `apple-touch-icon.png` — home-screen icon for iOS
- `icon-256.png` / `favicon-64.png` — icons (the favicon is also embedded in index.html)

## Pen, stacking and lock
- Pen: click = straight point, press-drag = curve point. Click a line end to continue it. Double-click or Enter to finish.
- Hold Alt to show curve handles (hidden by default). Ctrl/Cmd while dragging a handle moves one side only.
- Ctrl/Cmd+click: select from inside the pen, or step down through stacked lines with the Selection tool.
- Right-click: lock / unlock, bring to front / send to back. Keys: K, Shift+K, ] and [.
