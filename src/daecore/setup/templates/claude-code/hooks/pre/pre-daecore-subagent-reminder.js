#!/usr/bin/env node
// daecore-setup-template: v{{daecore_version}} sha:{{template_hash}} content_hash:{{installed_hash}}
// _daecore_owned: claude.hooks.pre-agent-daecore-reminder@1
//
// PreToolUse:Agent hook. The parent-facing hook adds the versioned child
// execution boundary to every delegated task. It is advisory because Claude
// Code does not expose a server-enforceable per-child MCP grant.
'use strict';

if (process.env.DAECORE_DISABLE === '1') process.exit(0);

const fs = require('fs');
const path = require('path');
const os = require('os');

(function () {
  const userHome = process.env.DAECORE_HOME || path.join(os.homedir(), '.daecore');
  const projectDir = process.env.CLAUDE_PROJECT_DIR || process.cwd();
  if (
    fs.existsSync(path.join(userHome, 'disabled')) ||
    fs.existsSync(path.join(projectDir, '.daecore', 'disabled'))
  ) { process.exit(0); }
})();

if (process.env.DAECORE_SUBAGENT_REMINDER === '0') process.exit(0);

const reminder = {{agent_use_policy_subagent_json}};

let input = {};
try { input = JSON.parse(fs.readFileSync(0, 'utf8')); } catch { process.exit(0); }
const subagentType = input.tool_input?.subagent_type || '';
if (subagentType === 'Explore' || subagentType === 'Plan') process.exit(0);

try { fs.writeSync(2, `\n${reminder}\n`); } catch { /* fail-open */ }
process.exit(0);
