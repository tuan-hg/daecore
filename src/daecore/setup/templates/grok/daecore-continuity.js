// _daecore_owned: cursor.hooks.continuity@1
//
// Cursor sessionStart hook: emits the Daecore Continuity Constitution as
// `additional_context`, Cursor's documented user-scoped model-visible
// channel. Static by design — the constitution is baked in at install
// time, so this rendering needs no Daecore process, daemon, CLI, or
// network, reads nothing from the session payload, and stays truthful
// whether or not the Daecore MCP server is connected. It emits no
// terminal output: additional_context reaches the model, not the
// transcript.
'use strict';

const CONSTITUTION = {{constitution_json}};

let drained = 0;
process.stdin.on('data', (chunk) => {
  // Consume the host's session payload without buffering it: the hook
  // uses none of it, and an unread pipe can block the host writer.
  drained += chunk.length;
});
process.stdin.on('error', () => {});
process.stdin.on('end', () => {
  try {
    process.stdout.write(
      JSON.stringify({ additional_context: CONSTITUTION }) + '\n',
    );
  } catch (err) {
    // A dead stdout means nothing can be delivered; exit quietly.
  }
  process.exit(0);
});
