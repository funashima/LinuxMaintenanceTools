{-# LANGUAGE OverloadedStrings #-}

module Pacifica.AptCommand
  ( checkSudoCredential
  , toProcess
  , renderCommand
  ) where

import qualified Data.Text as T

import Control.Exception (SomeException, try)
import Data.Text (Text)
import System.Exit (ExitCode(..))
import System.Process (readProcessWithExitCode)

import Pacifica.Types
  ( AptCommand(..)
  , PackageName(..)
  )

checkSudoCredential :: IO Bool
checkSudoCredential = do
  r <- try (readProcessWithExitCode "sudo" ["-n", "true"] "") :: IO (Either SomeException (ExitCode, String, String))
  case r of
    Left _ -> pure False
    Right (ExitSuccess, _, _) -> pure True
    Right _ -> pure False

toProcess :: AptCommand -> (FilePath, [String])
toProcess AptUpdate =
  ("sudo", ["-n", "env", "LC_ALL=C", "LANG=C", "apt-get", "update"])

toProcess AptListUpgradable =
  ("bash", ["-lc", "LC_ALL=C LANG=C apt list --upgradable 2>/dev/null"])

toProcess (AptUpgradeSelected pkgs) =
  ( "sudo"
  , ["-n", "env", "LC_ALL=C", "LANG=C", "apt-get", "install", "--only-upgrade", "-y"]
      <> map (T.unpack . unPackageName) pkgs
  )

toProcess AptAutoremoveDryRun =
  ("sudo", ["-n", "env", "LC_ALL=C", "LANG=C", "apt-get", "autoremove", "--dry-run"])

toProcess AptAutoremove =
  ("sudo", ["-n", "env", "LC_ALL=C", "LANG=C", "apt-get", "autoremove", "-y"])

renderCommand :: AptCommand -> Text
renderCommand AptUpdate =
  "sudo -n apt-get update"
renderCommand AptListUpgradable =
  "apt list --upgradable"
renderCommand (AptUpgradeSelected pkgs) =
  "sudo -n apt-get install --only-upgrade -y " <>
    T.unwords (map unPackageName pkgs)
renderCommand AptAutoremoveDryRun =
  "sudo -n apt-get autoremove --dry-run"
renderCommand AptAutoremove =
  "sudo -n apt-get autoremove -y"
