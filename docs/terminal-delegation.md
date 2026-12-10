# Terminal delegation — workspace agent owns PTYs

The bug: host (scriptschnellng) forked bash in its own pwd (binary dir) and
shared one global PTY. Fix: host is a relay, workspace agent (llmleaf-web)
owns every PTY.

## Host config (scriptschnellng)

```yaml
pty:
  host: "workspace-agent"           # do not fork locally
  createEndpoint: "http://127.0.0.1:3000/api/terminal/create"
  attachEndpoint: "ws://127.0.0.1:3000/api/terminal/{id}/attach"
  listEndpoint: "http://127.0.0.1:3000/api/terminal/list"
  singleton: false                  # one PTY per tab
  cwd: "${workspaceFolder}"        # resolved inside bwrap, never host pwd
  inheritEnv: false
  historyPerTab: true
  fallbackShell: "/workspace/scripts/isolated-shell.sh"
```

Until host is reconfigured, open each new tab with:

`bash /workspace/scripts/isolated-shell.sh`

or

`bash /tmp/agent-session/isolated-shell.sh`

## Workspace agent contract (llmleaf-web)

- `POST /api/terminal/create  {"cols":80,"rows":24} -> {"id","cwd":"/workspace","pid"}`
- `GET  /api/terminal/list   -> {"sessions":[{"id","cwd","histfile"}]}`
- `WS   /api/terminal/{id}/attach  <-> raw PTY bytes, JSON resize: {"resize":{"cols":80,"rows":24}}`
- `DELETE /api/terminal/{id}  -> {"removed": id}`

Auth: operator session cookie only. The control token (`[control].token`) is
not accepted: every core node holds it, and it must not double as a shell
credential. The WebSocket attach also refuses a cross-origin `Origin`. The
only other way in is the dev opt-in `[control].allow_unauthenticated = true`.

CWD is always `${WORKSPACE_FOLDER} -> /workspace -> current_dir`, per-tab
HISTFILE is `/tmp/agent-session/history.{id}`. The shell gets a minimal env
(PATH, HOME, USER, LOGNAME, SHELL, LANG, LANGUAGE, LC_ALL, LC_CTYPE, TZ, plus
TERM/HISTFILE/PWD),
never the server's own, so secrets passed to llmleaf-web via env stay out.

