# Terminal examples

These images use Daecore's terminal renderer. The command examples come from
retained local observations and show installation management; agents use memory
through MCP.

- **Ingestion:** an illustrated `add` flow with discovery and admission, workspace
  confirmation, classification and embedding. It uses the counts from a measured
  first add of one local workspace into an isolated installation on 2026-10-20
  UTC: 781 documents, 8,003 classified sections, 8,536 embedded texts and 8,701
  chunks. Command typing, intermediate positions and the condensed sequence are
  illustrative. Elapsed times are omitted so the illustration is not read as a
  benchmark. `cedar` is a neutral example path.
- **Status:** the Agents, Memory and Workspaces sections returned together by the
  installed status renderer on 2026-10-20 UTC, in their real order. Counts are
  unchanged; transient warnings are left out. Workspace names are replaced with
  neutral labels, and no paths, identifiers or memory text are retained.
- **Scope:** which memory and documents agents search, drawn on the same terminal
  grid. It is a still; `website` and `library` are example workspaces.

`example.json` contains only the reviewed display values. The animations are
illustrations and excerpts, not full command recordings or claims about the
viewer's installation. They type the command, show its selected stages, pause on
the result and repeat. Reduced-motion readers receive a static final frame.

Run `tools/render_terminal_assets.py` with the development Python and
`PYTHONPATH=src` to regenerate SVGs and ignored HTML previews. It reads no product
state. Serve `assets/terminal` on `127.0.0.1:8766`, then run
`playwright-cli run-code --filename=tools/capture_terminal_assets.js` from the
repository root in an open browser session. It writes the PNGs and the temporary
animation frames at device scale 2; the frames go under
`eval/private/readme-terminal/`. Finally run
`tools/render_terminal_assets.py --assemble-gifs` with Pillow installed.

Keep the light, dark and narrow versions together. The narrow versions reflow
the same fields through the terminal renderer rather than shrinking desktop text.
