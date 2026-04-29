{-# LANGUAGE OverloadedStrings #-}

module Pacifica.Event
  ( handleEvent
  , startCommand
  ) where

import Brick (BrickEvent(..), EventM)
import qualified Brick.Main as M
import qualified Data.Text as T
import qualified Data.Vector as Vec
import qualified Graphics.Vty as V

import Control.Concurrent (forkIO)
import Control.Monad (void)
import Control.Monad.IO.Class (liftIO)
import Control.Monad.State.Strict (gets, modify)
import System.Exit (ExitCode(..))

import Pacifica.AptCommand (renderCommand)
import Pacifica.AptParser (parseAptList, parseAutoremoveCandidates)
import Pacifica.Process (runCommandAndSend)
import Pacifica.Types
  ( AppEvent(..)
  , AppState(..)
  , AptCommand(..)
  , CommandResult(..)
  , CommandStream(..)
  , Mode(..)
  , Name
  , PackageEntry(..)
  , appendLogLine
  , selectedPackages
  , tshow
  )

handleEvent :: BrickEvent Name AppEvent -> EventM Name AppState ()
handleEvent ev =
  case ev of
    AppEvent (CommandOutput _cmd stream line) ->
      modify $ appendLogLine (formatCommandOutput stream line)

    AppEvent (CommandFinished cmd result) ->
      handleCommandFinished cmd result

    VtyEvent (V.EvKey (V.KChar 'q') []) ->
      M.halt

    VtyEvent (V.EvKey V.KEsc []) ->
      modify $ \st ->
        case appMode st of
          ConfirmUpgrade _ -> appendLogLine "Cancelled upgrade." st { appMode = Idle }
          ConfirmAutoremove _ -> appendLogLine "Cancelled autoremove." st { appMode = Idle }
          ErrorMode _ -> st { appMode = Idle }
          InfoMode _ -> st { appMode = Idle }
          _ -> st

    VtyEvent (V.EvKey V.KEnter []) -> do
      mode <- gets appMode
      case mode of
        ConfirmUpgrade pkgs ->
          startCommand (AptUpgradeSelected pkgs)
        ConfirmAutoremove _ ->
          startCommand AptAutoremove
        _ -> pure ()

    VtyEvent (V.EvKey V.KDown []) ->
      whenIdle moveDown

    VtyEvent (V.EvKey (V.KChar 'j') []) ->
      whenIdle moveDown

    VtyEvent (V.EvKey V.KUp []) ->
      whenIdle moveUp

    VtyEvent (V.EvKey (V.KChar 'k') []) ->
      whenIdle moveUp

    VtyEvent (V.EvKey (V.KChar ' ') []) ->
      whenIdle toggleCurrent

    VtyEvent (V.EvKey (V.KChar 'a') []) ->
      whenIdle selectAllPackages

    VtyEvent (V.EvKey (V.KChar 'c') []) ->
      whenIdle clearAllPackages

    VtyEvent (V.EvKey (V.KChar 'f') []) ->
      whenIdle toggleRefreshAfter

    VtyEvent (V.EvKey (V.KChar 'u') []) ->
      whenIdle (startCommand AptUpdate)

    VtyEvent (V.EvKey (V.KChar 'l') []) ->
      whenIdle (startCommand AptListUpgradable)

    VtyEvent (V.EvKey (V.KChar 'g') []) ->
      whenIdle prepareUpgrade

    VtyEvent (V.EvKey (V.KChar 'r') []) ->
      whenIdle (startCommand AptAutoremoveDryRun)

    _ ->
      pure ()

formatCommandOutput :: CommandStream -> T.Text -> T.Text
formatCommandOutput Stdout line = line
formatCommandOutput Stderr line = "[stderr] " <> line

whenIdle :: EventM Name AppState () -> EventM Name AppState ()
whenIdle action = do
  mode <- gets appMode
  case mode of
    Idle -> action
    InfoMode _ -> action
    ErrorMode _ -> action
    _ -> pure ()

moveDown :: EventM Name AppState ()
moveDown =
  modify $ \st ->
    let n = Vec.length (appPackages st)
        cur = appCursor st
    in st { appCursor = if n == 0 then 0 else min (n - 1) (cur + 1) }

moveUp :: EventM Name AppState ()
moveUp =
  modify $ \st ->
    st { appCursor = max 0 (appCursor st - 1) }

toggleCurrent :: EventM Name AppState ()
toggleCurrent =
  modify $ \st ->
    let idx = appCursor st
        entries = appPackages st
    in
      if idx < 0 || idx >= Vec.length entries
        then st
        else
          let e = entries Vec.! idx
              e' = e { pkgSelected = not (pkgSelected e) }
          in st { appPackages = entries Vec.// [(idx, e')] }

selectAllPackages :: EventM Name AppState ()
selectAllPackages =
  modify $ \st ->
    st { appPackages = Vec.map (\e -> e { pkgSelected = True }) (appPackages st) }

clearAllPackages :: EventM Name AppState ()
clearAllPackages =
  modify $ \st ->
    st { appPackages = Vec.map (\e -> e { pkgSelected = False }) (appPackages st) }

toggleRefreshAfter :: EventM Name AppState ()
toggleRefreshAfter =
  modify $ \st ->
    st { appRefreshAfter = not (appRefreshAfter st) }

prepareUpgrade :: EventM Name AppState ()
prepareUpgrade = do
  pkgs <- gets selectedPackages
  modify $ \st ->
    if null pkgs
      then appendLogLine "No packages selected." st { appMode = InfoMode "No packages selected." }
      else st { appMode = ConfirmUpgrade pkgs }

startCommand :: AptCommand -> EventM Name AppState ()
startCommand cmd = do
  chan <- gets appChan
  modify $ \st ->
    appendLogLine (">> Running: " <> renderCommand cmd) st { appMode = Running cmd }
  liftIO $ void $ forkIO $ runCommandAndSend chan cmd

handleCommandFinished :: AptCommand -> CommandResult -> EventM Name AppState ()
handleCommandFinished cmd result = do
  modify $ appendCommandResult cmd result

  if crExitCode result /= ExitSuccess
    then
      modify $ \st ->
        st { appMode = ErrorMode (failureMessage result) }
    else
      case cmd of
        AptUpdate ->
          startCommand AptListUpgradable

        AptListUpgradable -> do
          let entries = parseAptList (crStdout result)
          modify $ \st ->
            st
              { appPackages = Vec.fromList entries
              , appCursor = 0
              , appMode =
                  if null entries
                    then InfoMode "No upgradable packages found."
                    else Idle
              }

        AptUpgradeSelected _ -> do
          refresh <- gets appRefreshAfter
          if refresh
            then startCommand AptUpdate
            else modify $ \st -> st { appMode = Idle }

        AptAutoremoveDryRun -> do
          let pkgs = parseAutoremoveCandidates (crStdout result <> "\n" <> crStderr result)
          modify $ \st ->
            if null pkgs
              then st { appMode = InfoMode "No packages to autoremove." }
              else st { appMode = ConfirmAutoremove pkgs }

        AptAutoremove ->
          startCommand AptUpdate

failureMessage :: CommandResult -> T.Text
failureMessage r
  | "a password is required" `T.isInfixOf` crStderr r =
      "sudo credential expired. Quit and run: sudo -v && pacifica-tui"
  | otherwise =
      "Command failed with " <> tshow (crExitCode r) <> ". See log pane."

appendCommandResult :: AptCommand -> CommandResult -> AppState -> AppState
appendCommandResult cmd r =
  appendLogLine (">> Finished: " <> renderCommand cmd <> " => " <> tshow (crExitCode r))
    . appendExceptionalError r

appendExceptionalError :: CommandResult -> AppState -> AppState
appendExceptionalError r
  | crExitCode r == ExitFailure 127 && not (T.null (crStderr r)) =
      appendLogLine ("[exception] " <> crStderr r)
  | otherwise =
      id
