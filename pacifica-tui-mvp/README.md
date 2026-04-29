# Pacifica TUI

A small Haskell/Brick TUI prototype inspired by the Python/PyQt6 Pacifica APT manager.

This version is no longer a one-file sketch. It has been split into modules and now streams command output into the log pane while commands are running.

## Important policy

This program intentionally does **not** read, store, or cache sudo passwords.

Run it as:

```bash
sudo -v && cabal run pacifica-tui
```

All privileged APT operations are run via `sudo -n ...`.

If sudo credentials expire while the program is running, the command fails and the TUI tells you to restart after `sudo -v`.

## Controls

- `q`: quit
- `j` / `k` or arrow keys: move
- `Space`: select / unselect package
- `a`: select all
- `c`: clear all
- `f`: toggle refresh-after-upgrade
- `u`: run `apt-get update` and refresh list
- `l`: run `apt list --upgradable`
- `g`: confirm upgrade selected packages
- `r`: run `autoremove --dry-run` and confirm autoremove if candidates exist
- `Enter`: accept confirmation
- `Esc`: cancel confirmation / clear message

## Project layout

```text
app/Main.hs
src/Pacifica/App.hs
src/Pacifica/AptCommand.hs
src/Pacifica/AptParser.hs
src/Pacifica/Event.hs
src/Pacifica/Process.hs
src/Pacifica/Types.hs
src/Pacifica/UI.hs
src/Pacifica/Version.hs
test/Spec.hs
```

## Build and run

```bash
cabal update
cabal build
sudo -v && cabal run pacifica-tui
```

## Test

```bash
cabal test
```

The tests cover:

- APT `apt list --upgradable` parsing
- `autoremove --dry-run` candidate parsing
- version-diff classification
- Debian/Ubuntu revision classification

## GHC 9.14.1 note

GHC 9.14.1 includes `containers-0.8`. Current dependency resolution may fail because
`brick-2.12` depends on `config-ini-0.2.7.0`, whose published bound says
`containers < 0.8`.

This repository includes a `cabal.project` with:

```cabal
allow-newer:
  config-ini:containers
```

## Design notes

The main state machine is explicit:

```haskell
data Mode
  = Idle
  | Running AptCommand
  | ConfirmUpgrade [PackageName]
  | ConfirmAutoremove [PackageName]
  | InfoMode Text
  | ErrorMode Text
```

The process layer emits streaming events:

```haskell
data AppEvent
  = CommandOutput AptCommand CommandStream Text
  | CommandFinished AptCommand CommandResult
```

That makes long-running APT commands more usable than the earlier MVP, where output appeared only after command completion.


## v7 note

This archive includes a small follow-up cleanup after module splitting:

- `Pacifica.App` uses the imported `Name` type directly in the `App` signature.
- `Pacifica.UI` imports `ViewportType(..)` explicitly for `Vertical`.
- Streaming readers are exception-safe so a decoding/read exception does not leave the worker waiting forever.
