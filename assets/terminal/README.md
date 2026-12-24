# Terminal examples

These images use Daecore's terminal renderer. They show installation management;
agents use memory through MCP.

- **Ingestion:** an illustrated `add` flow: its review, its question answered
  yes, file discovery and per-file indexing. The renderer draws the review, the
  question, the approval and the verdict with the `add` command's own screen
  code, so the illustration changes when the command does. It uses the counts
  from a measured first add of one local workspace into an isolated
  installation on 2026-10-20 UTC: 781 files and 8,701 passages. Command typing,
  intermediate positions and the condensed sequence are illustrative. Elapsed times are omitted so the
  illustration is not read as a benchmark. `cedar` is a neutral example path.
- **Every other picture:** a still of one invented installation.
  `tools/terminal_screens.py` holds its example data and draws each screen with
  the command's own code, setup's full-screen first page included. A picture can
  show selected sections of a long screen; elapsed times are left out.

`example.json` contains only the reviewed counts of the ingestion animation. It
types the command, shows its selected stages, pauses on the result and repeats.
Reduced-motion readers receive a static final frame.

Run `tools/render_terminal_assets.py` with the development Python and
`PYTHONPATH=src` to redraw every SVG. It reads no product state. `--check` fails
when a picture no longer matches the command's screen, and a test runs it.

Only the ingestion animation needs more steps. Serve `assets/terminal` on
`127.0.0.1:8766`, then run
`playwright-cli run-code --filename=tools/capture_terminal_assets.js` from the
repository root in an open browser session. It writes the PNGs and the temporary
animation frames at device scale 2; the frames go under
`dist/terminal-frames/`. Finally run
`tools/render_terminal_assets.py --assemble-gifs` with Pillow installed.

Keep the light, dark and narrow versions together. The narrow versions reflow
the same fields through the terminal renderer rather than shrinking desktop text.
