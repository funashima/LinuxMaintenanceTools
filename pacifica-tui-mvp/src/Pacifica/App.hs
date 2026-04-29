{-# LANGUAGE OverloadedStrings #-}

module Pacifica.App
  ( runPacifica
  , initialState
  , app
  ) where

import Brick (App(..))
import qualified Brick.BChan as BChan
import qualified Brick.Main as M
import qualified Data.Vector as Vec
import qualified Graphics.Vty as V
import qualified Graphics.Vty.CrossPlatform as VtyPlatform

import Control.Monad (void)
import System.Exit (exitFailure)

import Pacifica.AptCommand (checkSudoCredential)
import Pacifica.Event (handleEvent, startCommand)
import Pacifica.Types
  ( AppEvent
  , AppState(..)
  , AptCommand(..)
  , Mode(..)
  , Name
  )
import Pacifica.UI (drawUI, theMap)

runPacifica :: IO ()
runPacifica = do
  ok <- checkSudoCredential
  if not ok
    then do
      putStrLn "sudo authentication is required."
      putStrLn ""
      putStrLn "Please run:"
      putStrLn ""
      putStrLn "    sudo -v && pacifica-tui"
      putStrLn ""
      putStrLn "This program intentionally does not read or cache sudo passwords."
      exitFailure
    else do
      chan <- BChan.newBChan 100
      let buildVty = VtyPlatform.mkVty V.defaultConfig
      initialVty <- buildVty
      void $ M.customMain initialVty buildVty (Just chan) app (initialState chan)

initialState :: BChan.BChan AppEvent -> AppState
initialState chan =
  AppState
    { appPackages = Vec.empty
    , appCursor = 0
    , appMode = Idle
    , appLogs = Vec.singleton "Pacifica TUI started."
    , appRefreshAfter = True
    , appChan = chan
    }

app :: App AppState AppEvent Name
app =
  App
    { appDraw = drawUI
    , appChooseCursor = M.neverShowCursor
    , appHandleEvent = handleEvent
    , appStartEvent = startCommand AptUpdate
    , appAttrMap = const theMap
    }
